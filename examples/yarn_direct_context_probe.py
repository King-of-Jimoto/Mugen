#!/usr/bin/env python3
"""Direct-context (no paging) YaRN probe, reconstructed 2026-12-21.

Origin: a Devin session ("MugenのKVキャッシュ・コンテキスト溢れテスト",
2026-12-21 13:26-17:57 JST) tested whether Qwen3.5 4B can read past its
nominal 262,144-token limit with no Mugen eviction, using YaRN 2x RoPE
scaling and a Q8_0 KV cache on a T4. The session died out_of_quota during
the 524,288-token run; its verification script was never committed or
attached and was lost with the session VM.

This file reconstructs that probe from the recorded conditions and the
recorded answer sequence 50 / 200 / 50 / 370. It is a reconstruction, not
the original script. The four variants are counterfactual fact changes:

  1. free=50,  standard=200, A on free     -> 50   (base)
  2. free=50,  standard=200, A on standard -> 200  (relevant change)
  3. free=50,  standard=370, A on free     -> 50   (irrelevant change)
  4. free=370, standard=200, A on free     -> 370  (relevant change)

Facts are placed at the head, middle and tail of filler text padded to a
target token checkpoint, so the answer requires binding facts that are
far apart. Recorded results (T4, Qwen3.5 4B Q4_K_M, KV Q8_0):

  512 tokens     standard / YaRN 2x : 4/4 both
  32,768 tokens  standard / YaRN 2x : 4/4 both
  278,528 tokens YaRN 2x            : 4/4, ingest 651 s (past nominal limit)
  524,288 tokens                    : unfinished (session out_of_quota);
                                      524k ctx allocation alone succeeded,
                                      T4 usage 14,375 MiB, ingest ETA ~35 min

Usage (real run, needs llama.cpp binaries and a GGUF model):

  python3 examples/yarn_direct_context_probe.py \
      --llama-cli /path/to/llama-cli \
      --model /path/to/Qwen3.5-4B-Q4_K_M.gguf \
      --checkpoints 512,32768,278528,524288 \
      --rope-scaling yarn --yarn-factor 2 \
      --out results.json

  # control run with native RoPE positions:
  ... --rope-scaling none

Dry run (no model; generates prompts and self-tests the scorer):

  python3 examples/yarn_direct_context_probe.py --dry-run
"""

from __future__ import annotations

import argparse
import math
import json
import re
import subprocess
import tempfile
import os
import sys
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    name: str
    free_limit: int
    standard_limit: int
    a_plan: str  # "free" or "standard"
    expected: int


VARIANTS = [
    Variant("base", 50, 200, "free", 50),
    Variant("a_switched_to_standard", 50, 200, "standard", 200),
    Variant("standard_limit_changed_irrelevant", 50, 370, "free", 50),
    Variant("free_limit_changed_relevant", 370, 200, "free", 370),
]

FILLER = (
    "この文書は検証用のフィラーです。会議の議事録、日報、仕様メモなど、"
    "質問とは無関係な記録がここに続きます。数値や固有名詞は含まれていません。"
)


def build_document(variant: Variant, target_tokens: int, count_tokens) -> str:
    """Head fact, filler, middle fact, filler, tail fact, question.

    Padding is sized by count_tokens(text) -> int so callers can plug in an
    exact tokenizer; the default estimator is approximate and reported as
    such in the output.
    """
    plan_name = "無料プラン" if variant.a_plan == "free" else "通常プラン"
    head = f"無料プランの上限は{variant.free_limit}件です。\n"
    middle = f"通常プランの上限は{variant.standard_limit}件です。\n"
    tail = f"A社は{plan_name}を契約しています。\n"
    question = "質問: A社の上限は何件ですか。数字だけを答えてください。\n答え:"
    fixed = head + middle + tail + question
    fixed_tokens = count_tokens(fixed)
    filler_tokens = max(count_tokens(FILLER + chr(10)), 1)
    reps = max(0, (target_tokens - fixed_tokens) // filler_tokens)
    half = reps // 2
    doc = (
        head
        + (FILLER + "\n") * half
        + middle
        + (FILLER + "\n") * (reps - half)
        + tail
        + question
    )
    return doc


def estimate_tokens(text: str) -> int:
    """Rough fallback when no tokenizer binary is given (~1 token / 1.5 chars
    for mixed Japanese text). Marked approximate in results."""
    return max(1, math.ceil(len(text) / 1.5))


def make_token_counter(tokenizer_bin: str | None, model: str | None):
    if not tokenizer_bin:
        return estimate_tokens, True

    def count(text: str) -> int:
        proc = subprocess.run(
            [tokenizer_bin, "-m", model, "--stdin", "--ids"],
            input=text,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"tokenizer failed: {proc.stderr[-500:]}")
        return len(re.findall(r"\d+", proc.stdout))

    return count, False


def score_answer(output: str, expected: int) -> bool:
    """True iff the first integer in the model output equals expected.

    Always returns a bool, including on empty/garbage output. (The lost
    original had an undefined return on the normal-completion path, which
    crashed the run after the 278,528-token checkpoint; that is the bug
    this reconstruction explicitly guards against.)
    """
    if not output:
        return False
    match = re.search(r"\d+", output)
    if match is None:
        return False
    return int(match.group()) == expected


def run_llama(args, prompt: str, checkpoint: int) -> str:
    # Prompt goes through a file: at 524k tokens it is ~800 KB of text,
    # which is needlessly close to argv limits.
    with tempfile.NamedTemporaryFile(
        "w", suffix=".txt", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(prompt)
        prompt_path = fh.name
    cmd = [
        args.llama_cli,
        "-m", args.model,
        "-c", str(max(args.ctx_size, checkpoint + args.predict + 512)),
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--temp", "0",
        "-n", str(args.predict),
        "--no-display-prompt",
        "-f", prompt_path,
    ]
    if args.rope_scaling == "yarn":
        cmd += [
            "--rope-scaling", "yarn",
            "--rope-scale", str(args.yarn_factor),
            "--yarn-orig-ctx", str(args.yarn_orig_ctx),
        ]
    if args.gpu_layers is not None:
        cmd += ["-ngl", str(args.gpu_layers)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    finally:
        os.unlink(prompt_path)
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-cli exited {proc.returncode}: {proc.stderr[-1000:]}"
        )
    return proc.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llama-cli", help="path to llama.cpp llama-cli binary")
    parser.add_argument("--model", help="path to GGUF model")
    parser.add_argument("--tokenizer-bin", help="optional llama-tokenize binary for exact counts")
    parser.add_argument(
        "--checkpoints", default="512,32768,278528,524288",
        help="comma-separated target token counts",
    )
    parser.add_argument("--rope-scaling", choices=["yarn", "none"], default="yarn")
    parser.add_argument("--yarn-factor", type=float, default=2.0)
    parser.add_argument("--yarn-orig-ctx", type=int, default=262144)
    parser.add_argument("--ctx-size", type=int, default=524288)
    parser.add_argument("--predict", type=int, default=64)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--timeout", type=int, default=7200, help="per-run seconds")
    parser.add_argument("--out", help="write JSON results to this path")
    parser.add_argument("--variants", help="comma-separated variant names to run (default: all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="generate prompts and self-test the scorer only")
    args = parser.parse_args()

    checkpoints = [int(x) for x in args.checkpoints.split(",") if x.strip()]
    variants = VARIANTS
    if args.variants:
        wanted = {x.strip() for x in args.variants.split(",") if x.strip()}
        variants = [v for v in VARIANTS if v.name in wanted]
        if not variants:
            parser.error(f"no variant matches {sorted(wanted)}")
    count_tokens, approximate = make_token_counter(args.tokenizer_bin, args.model)

    if args.dry_run:
        # Scorer self-test, including the normal-completion path.
        assert score_answer("50", 50) is True
        assert score_answer("答えは200件です", 200) is True
        assert score_answer("43", 1743) is False
        assert score_answer("", 50) is False
        assert score_answer("わかりません", 50) is False
        for target in checkpoints:
            for variant in variants:
                doc = build_document(variant, target, count_tokens)
                print(
                    f"checkpoint={target} variant={variant.name} "
                    f"expected={variant.expected} chars={len(doc)} "
                    f"est_tokens={count_tokens(doc)}"
                )
        print("dry-run OK (scorer self-test passed, prompts generated)")
        return 0

    if not args.llama_cli or not args.model:
        parser.error("--llama-cli and --model are required unless --dry-run")

    results = []
    for target in checkpoints:
        for variant in variants:
            prompt = build_document(variant, target, count_tokens)
            started = time.time()
            output = run_llama(args, prompt, target)
            elapsed = time.time() - started
            ok = score_answer(output, variant.expected)
            row = {
                "checkpoint_tokens": target,
                "variant": variant.name,
                "expected": variant.expected,
                "output": output.strip()[:200],
                "correct": ok,
                "elapsed_sec": round(elapsed, 2),
                "rope_scaling": args.rope_scaling,
                "yarn_factor": args.yarn_factor if args.rope_scaling == "yarn" else None,
                "kv_cache_type": "q8_0",
                "token_count_approximate": approximate,
            }
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    correct = sum(1 for r in results if r["correct"])
    print(f"total: {correct}/{len(results)} correct")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
    return 0 if correct == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
