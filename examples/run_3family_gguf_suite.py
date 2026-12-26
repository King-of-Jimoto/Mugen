#!/usr/bin/env python3
"""3-Family Real-GGUF Multi-Turn Verification & Telemetry Suite (Phase 12: Issue #90, F-W39).

Supports three diverse model architecture families through unmodified `llama.cpp` + `mugen_llama_cli`:
  1. `qwen3.5-4b`    : Dense GQA + `<think>` reasoning trace + streaming repack hysteresis
  2. `llama-3.1-8b`  : Standard RoPE GQA + `ContiguousShift` sliding ring
  3. `lfm3-hybrid`   : Hybrid Conv/Recurrent + Attention + `ContiguousReplay` 2-stage LCP delta
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

REQUIRED_TELEMETRY_KEYS: tuple[str, ...] = (
    "last_turn_ttft_ms",
    "prefill_evaluated_tokens",
    "lcp_saved_tokens",
    "zone1_reused_pages",
    "zone1_dma_pages",
    "retained_turn_zero_copy_hits",
    "think_repack_checks",
    "think_repack_applied",
    "think_repack_suppressed",
    "evicted_pages_total",
    "kv_seq_rm_calls",
    "peak_rss_bytes",
)


@dataclass(frozen=True)
class FamilyProfile:
    family_id: str
    expected_mode_b: str
    w_pin: int
    w_swap: int
    w_ring: int
    page_tokens: int
    allow_yarn_fallback: bool

    @property
    def physical_window(self) -> int:
        return self.w_pin + self.w_swap + self.w_ring


PROFILES: tuple[FamilyProfile, ...] = (
    FamilyProfile(
        family_id="qwen3.5-4b",
        expected_mode_b="ContiguousShift_or_ContiguousReplay",
        w_pin=256,
        w_swap=5888,
        w_ring=2048,
        page_tokens=64,
        allow_yarn_fallback=True,
    ),
    FamilyProfile(
        family_id="llama-3.1-8b",
        expected_mode_b="ContiguousShift",
        w_pin=256,
        w_swap=5888,
        w_ring=2048,
        page_tokens=64,
        allow_yarn_fallback=False,
    ),
    FamilyProfile(
        family_id="lfm3-hybrid",
        expected_mode_b="ContiguousReplay",
        w_pin=256,
        w_swap=5888,
        w_ring=2048,
        page_tokens=64,
        allow_yarn_fallback=True,
    ),
)


def validate_telemetry_schema(payload: dict[str, Any]) -> None:
    for key in REQUIRED_TELEMETRY_KEYS:
        if key not in payload:
            raise ValueError(f"F-W37 missing telemetry key: {key}")
    ttft = float(payload["last_turn_ttft_ms"])
    if ttft < 0.0:
        raise ValueError(f"F-W37 negative last_turn_ttft_ms: {ttft}")
    checks = int(payload["think_repack_checks"])
    applied = int(payload["think_repack_applied"])
    suppressed = int(payload["think_repack_suppressed"])
    if applied + suppressed != checks:
        raise ValueError(
            f"F-W37 think repack counter mismatch: {applied} + {suppressed} != {checks}"
        )


def build_synthetic_multi_turn_corpus(target_chars: int = 96_000) -> str:
    blocks = [
        "【第1節】B社 専用監査コードは 278,528 トークンに設定されています。\n",
    ]
    filler = (
        "標準運用手順に基づき、各ノードのログローテーションと整合性監査を定期実行します。"
        "キャッシュ境界の検査およびチェックサム検証はバックグラウンドで継続されます。\n"
    )
    while sum(len(x) for x in blocks) < target_chars // 2:
        blocks.append(filler)
    blocks.append("【中間節】A社 契約プラン初期上限は 50 件と定義されていました。\n")
    while sum(len(x) for x in blocks) < target_chars:
        blocks.append(filler)
    blocks.append("【最終改定節】A社 契約プラン最新上限は 200 件へ正式に改定されました。\n")
    return "".join(blocks)


def run_live_family(
    cli_bin: Path,
    profile: FamilyProfile,
    gguf_path: Path,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"mugen_3fam_{profile.family_id}_") as tmp:
        tmp_dir = Path(tmp)
        session_dir = tmp_dir / "session"
        corpus_path = tmp_dir / "corpus.txt"
        tel1_path = tmp_dir / "telemetry_turn1.json"
        tel2_path = tmp_dir / "telemetry_turn2.json"
        corpus_path.write_text(build_synthetic_multi_turn_corpus(), encoding="utf-8")

        base_cmd = [
            str(cli_bin),
            "--model",
            str(gguf_path),
            "--session",
            str(session_dir),
            "--w-pin",
            str(profile.w_pin),
            "--w-swap",
            str(profile.w_swap),
            "--w-ring",
            str(profile.w_ring),
            "--page-tokens",
            str(profile.page_tokens),
            "--max-tokens",
            "64",
            "--temp",
            "0.0",
        ]
        if profile.allow_yarn_fallback:
            base_cmd.append("--allow-yarn-redecode-fallback")

        cmd1 = [
            *base_cmd,
            "--ingest-file",
            str(corpus_path),
            "--prompt",
            "B社 専用監査コードのトークン数を答えてください。",
            "--telemetry-json",
            str(tel1_path),
        ]
        r1 = subprocess.run(cmd1, capture_output=True, text=True, check=False)
        if r1.returncode != 0:
            raise RuntimeError(f"{profile.family_id} Turn 1 failed:\n{r1.stderr}")
        tel1 = json.loads(tel1_path.read_text(encoding="utf-8"))
        validate_telemetry_schema(tel1)

        cmd2 = [
            *base_cmd,
            "--prompt",
            "A社 契約プランの最新上限件数を答えてください。",
            "--telemetry-json",
            str(tel2_path),
        ]
        r2 = subprocess.run(cmd2, capture_output=True, text=True, check=False)
        if r2.returncode != 0:
            raise RuntimeError(f"{profile.family_id} Turn 2 cold-resume failed:\n{r2.stderr}")
        tel2 = json.loads(tel2_path.read_text(encoding="utf-8"))
        validate_telemetry_schema(tel2)

        return {
            "family": profile.family_id,
            "physical_window": profile.physical_window,
            "turn1_answer": r1.stdout.strip(),
            "turn2_answer": r2.stdout.strip(),
            "turn1_telemetry": tel1,
            "turn2_telemetry": tel2,
        }


def run_dry_run() -> int:
    assert len(PROFILES) == 3
    for prof in PROFILES:
        assert prof.physical_window == 8192
        assert (prof.w_swap % prof.page_tokens) == 0
        assert (prof.w_ring % prof.page_tokens) == 0

    corpus = build_synthetic_multi_turn_corpus(16_384)
    assert "278,528" in corpus and "200 件" in corpus

    sample_telemetry = {
        "last_turn_ttft_ms": 14.25,
        "prefill_evaluated_tokens": 512,
        "lcp_saved_tokens": 256,
        "zone1_reused_pages": 4,
        "zone1_dma_pages": 2,
        "retained_turn_zero_copy_hits": 1,
        "think_repack_checks": 3,
        "think_repack_applied": 1,
        "think_repack_suppressed": 2,
        "evicted_pages_total": 48,
        "kv_seq_rm_calls": 6,
        "peak_rss_bytes": 67108864,
    }
    validate_telemetry_schema(sample_telemetry)
    print(
        "run_3family_gguf_suite dry-run OK "
        "(qwen3.5-4b / llama-3.1-8b / lfm3-hybrid profiles & F-W37 telemetry schema verified)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mugen-llama-cli", default="build_llama/mugen_llama_cli")
    parser.add_argument("--qwen-gguf", default="")
    parser.add_argument("--llama-gguf", default="")
    parser.add_argument("--lfm3-gguf", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run:
        return run_dry_run()

    cli_bin = Path(args.mugen_llama_cli)
    mapping = {
        "qwen3.5-4b": args.qwen_gguf,
        "llama-3.1-8b": args.llama_gguf,
        "lfm3-hybrid": args.lfm3_gguf,
    }
    if not any(mapping.values()):
        print(
            "error: at least one of --qwen-gguf, --llama-gguf, or --lfm3-gguf is required unless --dry-run",
            file=sys.stderr,
        )
        return 2

    results = []
    for prof in PROFILES:
        mpath = mapping.get(prof.family_id, "")
        if mpath:
            results.append(run_live_family(cli_bin, prof, Path(mpath)))

    summary = {"families_evaluated": len(results), "results": results}
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
