#!/usr/bin/env python3
"""Direct-context (no paging) YaRN 524k counterfactual probe with atomic --resume & profiling.

Reconstructs and extends the 4-variant counterfactual direct-context probe
(expected sequence: 50 / 200 / 50 / 370) across 512..524,288-token checkpoints:

  1. free=50,  standard=200, A on free     -> 50   (base)
  2. free=50,  standard=200, A on standard -> 200  (relevant change)
  3. free=50,  standard=370, A on free     -> 50   (irrelevant change)
  4. free=370, standard=200, A on free     -> 370  (relevant change)

Phase 10-1 upgrades (Issues #63, #78, F-W24, F-W25):
  - Atomic per-trial JSON envelope persistence (`tempfile.NamedTemporaryFile` + `os.replace`)
    so mid-run timeouts or `out_of_quota` terminations never lose completed trials.
  - `--resume` skipping completed `(checkpoint_tokens, variant)` pairs with strict F-W24
    condition mismatch / tamper validation (`model_basename`, `rope_scaling`, `yarn_factor`,
    `yarn_orig_ctx`, `kv_cache_type`).
  - `llama-cli` stderr throughput & VRAM buffer parsing (`prefill_tok_per_sec`, `eval_tok_per_sec`,
    `reported_vram_mib`), child peak RSS tracking, and Direct-Read -> Mugen 3-Zone Paging
    crossover summary generation.
  - Comprehensive `--dry-run` self-tests (`F-W25`) requiring no GGUF model or GPU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
try:
    import resource
except ImportError:  # Windows does not provide stdlib `resource`
    resource = None
import subprocess
import sys
import tempfile
import time
from typing import Any


@dataclass(frozen=True)
class Variant:
    name: str
    free_limit: int
    standard_limit: int
    a_plan: str  # "free" or "standard"
    expected: int


VARIANTS: list[Variant] = [
    Variant("base", 50, 200, "free", 50),
    Variant("a_switched_to_standard", 50, 200, "standard", 200),
    Variant("standard_limit_changed_irrelevant", 50, 370, "free", 50),
    Variant("free_limit_changed_relevant", 370, 200, "free", 370),
]

FILLER = (
    "この文書は検証用のフィラーです。会議の議事録、日報、仕様メモなど、"
    "質問とは無関係な記録がここに続きます。数値や固有名詞は含まれていません。"
)

DEFAULT_KV_CACHE_TYPE = "q8_0"

_REQUIRED_META_KEYS: tuple[str, ...] = (
    "model_basename",
    "rope_scaling",
    "yarn_factor",
    "yarn_orig_ctx",
    "kv_cache_type",
)

_RE_PROMPT_EVAL = re.compile(
    r"prompt eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens\s*\([^)]*?([\d.]+)\s*tokens per second\)",
    re.IGNORECASE,
)
_RE_EVAL_TIME = re.compile(
    r"(?<!prompt\s)eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*(?:runs|tokens)\s*\([^)]*?([\d.]+)\s*tokens per second\)",
    re.IGNORECASE,
)
_RE_BUFFER_MIB = re.compile(
    r"(?P<label>(?:CUDA\d*|Metal|ROCm\d*|SYCL\d*|Vulkan\d*|CPU)[^\n=]{0,40}?buffer size)\s*=\s*(?P<mib>[\d.]+)\s*MiB",
    re.IGNORECASE,
)
_GPU_BACKEND_TOKENS: tuple[str, ...] = ("cuda", "metal", "rocm", "sycl", "vulkan")


def _ru_maxrss_to_mib(ru_maxrss: int, platform: str | None = None) -> float:
    plat = platform if platform is not None else sys.platform
    if plat == "darwin":
        return round(ru_maxrss / (1024.0 * 1024.0), 3)
    return round(ru_maxrss / 1024.0, 3)


def get_peak_child_rss_mib() -> float:
    if resource is None:
        return 0.0
    return _ru_maxrss_to_mib(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def build_document(variant: Variant, target_tokens: int, count_tokens) -> str:
    """Head fact, filler, middle fact, filler, tail fact, question."""
    plan_name = "無料プラン" if variant.a_plan == "free" else "通常プラン"
    head = f"無料プランの上限は{variant.free_limit}件です。\n"
    middle = f"通常プランの上限は{variant.standard_limit}件です。\n"
    tail = f"A社は{plan_name}を契約しています。\n"
    question = "質問: A社の上限は何件ですか。数字だけを答えてください。\n答え:"
    fixed = head + middle + tail + question
    fixed_tokens = count_tokens(fixed)
    filler_tokens = max(count_tokens(FILLER + "\n"), 1)
    reps = max(0, (target_tokens - fixed_tokens) // filler_tokens)
    half = reps // 2
    return (
        head
        + (FILLER + "\n") * half
        + middle
        + (FILLER + "\n") * (reps - half)
        + tail
        + question
    )


def estimate_tokens(text: str) -> int:
    """Rough fallback when no tokenizer binary is given (~1 token / 1.5 chars)."""
    return max(1, math.ceil(len(text) / 1.5))


def make_token_counter(tokenizer_bin: str | None, model: str | None):
    if not tokenizer_bin:
        return estimate_tokens, True

    def count(text: str) -> int:
        proc = subprocess.run(
            [tokenizer_bin, "-m", str(model or ""), "--stdin", "--ids"],
            input=text,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"tokenizer failed: {proc.stderr[-500:]}")
        return len(re.findall(r"\d+", proc.stdout))

    return count, False


def score_answer(output: str, expected: int) -> bool:
    """True iff the first integer in the model output equals expected."""
    if not output:
        return False
    match = re.search(r"\d+", output)
    if match is None:
        return False
    return int(match.group()) == expected


def parse_llama_stderr_metrics(stderr_text: str) -> dict[str, Any]:
    """Extract throughput and VRAM buffer telemetry from `llama-cli` stderr."""
    metrics: dict[str, Any] = {
        "prompt_eval_tokens": None,
        "prefill_tok_per_sec": None,
        "eval_tokens": None,
        "eval_tok_per_sec": None,
        "reported_vram_mib": None,
        "buffer_breakdown_mib": {},
    }
    if not stderr_text:
        return metrics

    m_prompt = _RE_PROMPT_EVAL.search(stderr_text)
    if m_prompt:
        metrics["prompt_eval_tokens"] = int(m_prompt.group(1))
        metrics["prefill_tok_per_sec"] = float(m_prompt.group(2))

    m_eval = _RE_EVAL_TIME.search(stderr_text)
    if m_eval:
        metrics["eval_tokens"] = int(m_eval.group(1))
        metrics["eval_tok_per_sec"] = float(m_eval.group(2))

    breakdown: dict[str, float] = {}
    gpu_total_mib = 0.0
    found_gpu = False
    for match in _RE_BUFFER_MIB.finditer(stderr_text):
        label = " ".join(match.group("label").strip().split())
        mib = float(match.group("mib"))
        breakdown[label] = mib
        if any(tok in label.lower() for tok in _GPU_BACKEND_TOKENS):
            gpu_total_mib += mib
            found_gpu = True

    metrics["buffer_breakdown_mib"] = breakdown
    if found_gpu:
        metrics["reported_vram_mib"] = round(gpu_total_mib, 2)
    return metrics


def build_expected_meta(args: argparse.Namespace, approximate: bool) -> dict[str, Any]:
    model_name = Path(args.model).name if args.model else "unknown"
    return {
        "model_basename": model_name,
        "rope_scaling": str(args.rope_scaling),
        "yarn_factor": float(args.yarn_factor) if args.rope_scaling == "yarn" else None,
        "yarn_orig_ctx": int(args.yarn_orig_ctx) if args.rope_scaling == "yarn" else None,
        "kv_cache_type": str(getattr(args, "kv_cache_type", DEFAULT_KV_CACHE_TYPE)),
        "token_count_approximate": bool(approximate),
    }


def _meta_equal(key: str, actual: Any, expected: Any) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    if key == "yarn_factor":
        try:
            return abs(float(actual) - float(expected)) < 1e-9
        except (TypeError, ValueError):
            return False
    if key == "yarn_orig_ctx":
        try:
            return int(actual) == int(expected)
        except (TypeError, ValueError):
            return False
    return str(actual) == str(expected)


def load_and_validate_resume(
    out_path: str | Path,
    expected_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Load existing checkpoint JSON and enforce F-W24 experimental condition integrity."""
    path = Path(out_path)
    if not path.exists():
        return []

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed checkpoint JSON {path}: {exc}") from exc

    if isinstance(payload, list):
        raise ValueError(
            f"F-W24: refusing --resume on legacy list-only JSON {path} without 'meta' envelope"
        )
    if not isinstance(payload, dict) or not isinstance(payload.get("meta"), dict):
        raise ValueError(f"F-W24: missing 'meta' dictionary in {path}")

    existing_meta = payload["meta"]
    mismatches: list[str] = []
    for key in _REQUIRED_META_KEYS:
        if key not in existing_meta:
            mismatches.append(f"{key}: missing")
        elif not _meta_equal(key, existing_meta[key], expected_meta[key]):
            mismatches.append(
                f"{key}: existing={existing_meta[key]!r} != expected={expected_meta[key]!r}"
            )
    if mismatches:
        raise ValueError(f"F-W24 condition mismatch in {path}: " + "; ".join(mismatches))

    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError(f"Invalid 'results' list in {path}")
    return list(results)


def compute_summary(
    results: list[dict[str, Any]],
    expected_variants_per_ckpt: int = len(VARIANTS),
) -> dict[str, Any]:
    by_ckpt: dict[int, list[dict[str, Any]]] = {}
    for row in results:
        by_ckpt.setdefault(int(row["checkpoint_tokens"]), []).append(row)

    per_ckpt: dict[str, dict[str, Any]] = {}
    verified_ceiling: int | None = None
    all_rates: list[float] = []
    all_rss: list[float] = []
    total_correct = 0

    for ckpt in sorted(by_ckpt):
        rows = by_ckpt[ckpt]
        correct = sum(1 for r in rows if r.get("correct"))
        total_correct += correct
        total = len(rows)
        rates = [
            float(r["prefill_tok_per_sec"])
            for r in rows
            if r.get("prefill_tok_per_sec") is not None
        ]
        rss_vals = [
            float(r["peak_child_rss_mib"])
            for r in rows
            if r.get("peak_child_rss_mib") is not None
        ]
        vram_vals = [
            float(r["reported_vram_mib"])
            for r in rows
            if r.get("reported_vram_mib") is not None
        ]
        approx_toks = [
            int(r["approx_input_tokens"])
            for r in rows
            if r.get("approx_input_tokens") is not None
        ]
        all_rates.extend(rates)
        all_rss.extend(rss_vals)
        full_pass = (total >= expected_variants_per_ckpt) and (correct == total)
        if full_pass:
            verified_ceiling = ckpt

        per_ckpt[str(ckpt)] = {
            "correct": correct,
            "total": total,
            "accuracy": round(correct / total, 4) if total else 0.0,
            "full_pass_4_of_4": full_pass,
            "approx_input_tokens": round(sum(approx_toks) / len(approx_toks))
            if approx_toks
            else None,
            "prefill_tok_per_sec": round(sum(rates) / len(rates), 2) if rates else None,
            "peak_child_rss_mib": round(max(rss_vals), 3) if rss_vals else None,
            "reported_vram_mib": round(max(vram_vals), 2) if vram_vals else None,
        }

    if verified_ceiling is not None:
        rec = (
            f"Verified Direct-Read ceiling is {verified_ceiling} tokens "
            f"({expected_variants_per_ckpt}/{expected_variants_per_ckpt} counterfactual accuracy); "
            "switch to Mugen 3-Zone SSD paging beyond this boundary."
        )
    else:
        rec = "Direct-Read 4/4 ceiling not yet verified across all variants."

    return {
        "total_trials": len(results),
        "correct_trials": total_correct,
        "overall_accuracy": round(total_correct / len(results), 4) if results else 0.0,
        "prefill_tok_per_sec": round(sum(all_rates) / len(all_rates), 2)
        if all_rates
        else None,
        "peak_child_rss_mib": round(max(all_rss), 3) if all_rss else None,
        "verified_direct_read_ceiling_tokens": verified_ceiling,
        "crossover_recommendation": rec,
        "per_checkpoint": per_ckpt,
    }


def atomic_write_envelope(
    out_path: str | Path,
    meta: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    expected_variants_per_ckpt: int = len(VARIANTS),
) -> None:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    envelope = {
        "meta": meta,
        "results": results,
        "summary": compute_summary(
            results, expected_variants_per_ckpt=expected_variants_per_ckpt
        ),
    }
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            json.dump(envelope, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def run_llama(args: argparse.Namespace, prompt: str, checkpoint: int) -> tuple[str, dict[str, Any]]:
    with tempfile.NamedTemporaryFile(
        "w", suffix=".txt", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(prompt)
        prompt_path = fh.name
    cmd = [
        args.llama_cli,
        "-m",
        args.model,
        "-c",
        str(max(args.ctx_size, checkpoint + args.predict + 512)),
        "-ctk",
        str(getattr(args, "kv_cache_type", DEFAULT_KV_CACHE_TYPE)),
        "-ctv",
        str(getattr(args, "kv_cache_type", DEFAULT_KV_CACHE_TYPE)),
        "--temp",
        "0",
        "-n",
        str(args.predict),
        "--no-display-prompt",
        "-f",
        prompt_path,
    ]
    if args.rope_scaling == "yarn":
        cmd += [
            "--rope-scaling",
            "yarn",
            "--rope-scale",
            str(args.yarn_factor),
            "--yarn-orig-ctx",
            str(args.yarn_orig_ctx),
        ]
    if args.gpu_layers is not None:
        cmd += ["-ngl", str(args.gpu_layers)]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=args.timeout, check=False
        )
    finally:
        try:
            os.unlink(prompt_path)
        except OSError:
            pass
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-cli exited {proc.returncode}: {(proc.stderr or '')[-1000:]}"
        )
    telemetry = parse_llama_stderr_metrics(proc.stderr or "")
    telemetry["peak_child_rss_mib"] = get_peak_child_rss_mib()
    return proc.stdout, telemetry


def run_dry_run_self_tests(
    checkpoints: list[int],
    variants: list[Variant],
    count_tokens,
) -> int:
    # 1. Counterfactual scorer self-tests
    assert score_answer("50", 50) is True
    assert score_answer("答えは200件です", 200) is True
    assert score_answer("43", 1743) is False
    assert score_answer("", 50) is False
    assert score_answer("わかりません", 50) is False
    assert [v.expected for v in VARIANTS] == [50, 200, 50, 370]

    for target in checkpoints:
        for variant in variants:
            doc = build_document(variant, target, count_tokens)
            print(
                f"checkpoint={target} variant={variant.name} "
                f"expected={variant.expected} chars={len(doc)} "
                f"est_tokens={count_tokens(doc)}"
            )

    # 2. llama-cli stderr telemetry parser self-test
    sample_stderr = (
        "llm_load_tensors: CUDA0 model buffer size = 2810.50 MiB\n"
        "llama_kv_cache_init: CUDA0 KV buffer size = 11052.00 MiB\n"
        "llama_new_context_with_model: CUDA0 compute buffer size = 512.50 MiB\n"
        "llama_print_timings: prompt eval time = 651000.00 ms / 278528 tokens "
        "( 2.34 ms per token, 427.85 tokens per second)\n"
        "llama_print_timings:        eval time =   800.00 ms /    16 runs   "
        "( 50.00 ms per token,    20.00 tokens per second)\n"
    )
    parsed = parse_llama_stderr_metrics(sample_stderr)
    assert parsed["prompt_eval_tokens"] == 278528
    assert abs(parsed["prefill_tok_per_sec"] - 427.85) < 1e-6
    assert abs(parsed["eval_tok_per_sec"] - 20.0) < 1e-6
    assert abs(parsed["reported_vram_mib"] - 14375.0) < 1e-2

    # 3. Atomic checkpoint write, --resume skip, and F-W24 tamper guard self-tests
    meta = {
        "model_basename": "Qwen3.5-4B-Q4_K_M.gguf",
        "rope_scaling": "yarn",
        "yarn_factor": 2.0,
        "yarn_orig_ctx": 262144,
        "kv_cache_type": DEFAULT_KV_CACHE_TYPE,
        "token_count_approximate": True,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        out_p = Path(tmpdir) / "yarn_probe.json"
        seed_rows = [
            {
                "checkpoint_tokens": 278528,
                "variant": v.name,
                "expected": v.expected,
                "output": str(v.expected),
                "correct": True,
                "elapsed_sec": 651.0,
                "approx_input_tokens": 278528,
                "prefill_tok_per_sec": 427.85,
                "reported_vram_mib": 14375.0,
                "peak_child_rss_mib": 512.0,
            }
            for v in VARIANTS
        ]
        atomic_write_envelope(out_p, meta, seed_rows)
        resumed = load_and_validate_resume(out_p, meta)
        assert len(resumed) == 4
        saved_env = json.loads(out_p.read_text(encoding="utf-8"))
        assert saved_env["summary"]["verified_direct_read_ceiling_tokens"] == 278528

        for tampered in (
            {**meta, "rope_scaling": "none", "yarn_factor": None, "yarn_orig_ctx": None},
            {**meta, "yarn_factor": 4.0},
            {**meta, "yarn_orig_ctx": 32768},
            {**meta, "model_basename": "OtherModel.gguf"},
            {**meta, "kv_cache_type": "f16"},
        ):
            try:
                load_and_validate_resume(out_p, tampered)
                raise AssertionError(f"F-W24 failed to reject mismatched meta: {tampered}")
            except ValueError:
                pass

    print(
        "dry-run OK (scorer, atomic resume, F-W24 tamper guard, and telemetry parser self-tests passed)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llama-cli", help="path to llama.cpp llama-cli binary")
    parser.add_argument("--model", help="path to GGUF model")
    parser.add_argument(
        "--tokenizer-bin", help="optional llama-tokenize binary for exact counts"
    )
    parser.add_argument(
        "--checkpoints",
        default="512,32768,278528,524288",
        help="comma-separated target token counts",
    )
    parser.add_argument("--rope-scaling", choices=["yarn", "none"], default="yarn")
    parser.add_argument("--yarn-factor", type=float, default=2.0)
    parser.add_argument("--yarn-orig-ctx", type=int, default=262144)
    parser.add_argument("--ctx-size", type=int, default=524288)
    parser.add_argument(
        "--kv-cache-type",
        default=DEFAULT_KV_CACHE_TYPE,
        help=f"llama.cpp KV cache quantization type for -ctk/-ctv (default: {DEFAULT_KV_CACHE_TYPE})",
    )
    parser.add_argument("--predict", type=int, default=64)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--timeout", type=int, default=7200, help="per-run seconds")
    parser.add_argument("--out", help="write JSON results envelope to this path")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from existing --out JSON envelope after F-W24 condition check",
    )
    parser.add_argument(
        "--variants", help="comma-separated variant names to run (default: all)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run counterfactual scorer, prompt, atomic resume, F-W24, and telemetry self-tests",
    )
    args = parser.parse_args(argv)

    checkpoints = [int(x) for x in args.checkpoints.split(",") if x.strip()]
    variants = VARIANTS
    if args.variants:
        wanted = {x.strip() for x in args.variants.split(",") if x.strip()}
        variants = [v for v in VARIANTS if v.name in wanted]
        if not variants:
            parser.error(f"no variant matches {sorted(wanted)}")
    count_tokens, approximate = make_token_counter(args.tokenizer_bin, args.model)

    if args.dry_run:
        return run_dry_run_self_tests(checkpoints, variants, count_tokens)

    if args.resume and not args.out:
        parser.error("--resume requires --out <path>")
    if not args.llama_cli or not args.model:
        parser.error("--llama-cli and --model are required unless --dry-run")

    meta = build_expected_meta(args, approximate)
    results: list[dict[str, Any]] = []
    if args.resume:
        try:
            results = load_and_validate_resume(args.out, meta)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    completed = {(int(r["checkpoint_tokens"]), str(r["variant"])) for r in results}

    for target in checkpoints:
        for variant in variants:
            if (target, variant.name) in completed:
                continue
            prompt = build_document(variant, target, count_tokens)
            approx_toks = count_tokens(prompt)
            started = time.time()
            output, telemetry = run_llama(args, prompt, target)
            elapsed = time.time() - started
            ok = score_answer(output, variant.expected)
            row = {
                "checkpoint_tokens": target,
                "variant": variant.name,
                "expected": variant.expected,
                "output": output.strip()[:200],
                "correct": ok,
                "elapsed_sec": round(elapsed, 2),
                "approx_input_tokens": approx_toks,
                "rope_scaling": args.rope_scaling,
                "yarn_factor": args.yarn_factor if args.rope_scaling == "yarn" else None,
                "kv_cache_type": str(args.kv_cache_type),
                "token_count_approximate": approximate,
                **telemetry,
            }
            results.append(row)
            completed.add((target, variant.name))
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if args.out:
                atomic_write_envelope(
                    args.out,
                    meta,
                    results,
                    expected_variants_per_ckpt=len(variants),
                )

    correct = sum(1 for r in results if r["correct"])
    print(f"total: {correct}/{len(results)} correct")
    if args.out:
        atomic_write_envelope(
            args.out,
            meta,
            results,
            expected_variants_per_ckpt=len(variants),
        )
    return 0 if correct == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
