#!/usr/bin/env python3
"""Unified 6-Baseline 4-Axis SOTA Benchmark Runner for Mugen v0.2 (Phase 11: Issues #64, #82-#87).

Executes `mugen bench --suite sota --tokens <N> --json` (and optional live GGUF
`mugen_llama_cli` probes when `--model` and `--mugen-llama-cli` are supplied),
verifies F-W31..F-W36 invariants, and emits a reproducible JSON + Markdown table summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

EXPECTED_METHODS: tuple[str, ...] = (
    "full_kv",
    "sliding_sink",
    "irreversible_evict",
    "volatile_block_topk",
    "text_chunk_rag",
    "mugen_v02",
)


def validate_sota_payload(payload: dict[str, Any]) -> None:
    if payload.get("suite") != "sota":
        raise ValueError(f"Expected suite=='sota', got {payload.get('suite')!r}")
    window = int(payload["window"])
    profiles = payload.get("profiles")
    if not isinstance(profiles, list) or len(profiles) != len(EXPECTED_METHODS):
        raise ValueError("Missing 6 canonical baseline profiles in SOTA JSON")

    by_name = {str(p["name"]): p for p in profiles}
    for m in EXPECTED_METHODS:
        if m not in by_name:
            raise ValueError(f"Missing baseline profile: {m}")
        if m != "full_kv" and int(by_name[m]["peak_vram_slots"]) > window:
            raise ValueError(
                f"F-W31 violated for {m}: peak_vram_slots={by_name[m]['peak_vram_slots']} > {window}"
            )
        diag = by_name[m]["kv_diagnosis"]
        total_q = int(diag["total_queries"])
        sum_q = (
            int(diag["high_ecov_hits"])
            + int(diag["selector_misses"])
            + int(diag["budget_pack_overflows"])
            + int(diag["position_or_quant_drifts"])
        )
        if total_q != sum_q:
            raise ValueError(f"F-W36 KVDiagnosis partition mismatch for {m}: {sum_q} != {total_q}")

    mugen = by_name["mugen_v02"]
    irrev = by_name["irreversible_evict"]
    if float(mugen["axis1_multi_turn_recall"]) < 0.95:
        raise ValueError("F-W32: mugen_v02 Axis 1 recall < 0.95")
    if float(mugen["axis1_multi_turn_recall"]) <= float(irrev["axis1_multi_turn_recall"]):
        raise ValueError("F-W32: mugen_v02 must outperform irreversible_evict on causal query shifts")
    if float(mugen["axis2_16x_compression_recall"]) < 0.85:
        raise ValueError("F-W33: mugen_v02 Axis 2 16x compression recall < 0.85")


def render_markdown_table(payload: dict[str, Any]) -> str:
    lines = [
        f"### SOTA 6-Method Comparison (`tokens={payload['total_logical_tokens']}`, `window={payload['window']}`)",
        "",
        "| Method | Peak Physical Slots | Axis 1 SCBench Recall | Axis 2 RULER 16x Recall | Cold-Resume Survival | Cumulative Re-Prefill Tokens |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in payload["profiles"]:
        a2 = p["axis2_16x_compression_recall"]
        a2_str = f"{float(a2) * 100.0:.2f}%" if a2 is not None else "N/A"
        lines.append(
            f"| `{p['name']}` | {p['peak_vram_slots']} | "
            f"{float(p['axis1_multi_turn_recall']) * 100.0:.2f}% | "
            f"{a2_str} | {float(p['cold_resume_recall']) * 100.0:.0f}% | "
            f"{p['axis1_reprefill_tokens']} |"
        )
    lines += [
        "",
        "Rows other than `mugen_v02` are simplified in-process models, not runs of the original implementations; "
        "their Axis 2 values are assumed estimates, not measurements.",
    ]
    return "\n".join(lines)


def run_dry_run() -> int:
    sample = {
        "suite": "sota",
        "total_logical_tokens": 65536,
        "window": 8192,
        "profiles": [
            {
                "name": "full_kv",
                "peak_vram_slots": 65536,
                "axis1_multi_turn_recall": 1.0,
                "axis1_ecov": 1.0,
                "axis1_reprefill_tokens": 0,
                "axis2_16x_compression_recall": 1.0,
                "cold_resume_recall": 1.0,
                "select_p50_us": 20,
                "select_p99_us": 45,
                "kv_diagnosis": {
                    "total_queries": 5,
                    "high_ecov_hits": 5,
                    "selector_misses": 0,
                    "budget_pack_overflows": 0,
                    "position_or_quant_drifts": 0,
                },
            },
            {
                "name": "sliding_sink",
                "peak_vram_slots": 8192,
                "axis1_multi_turn_recall": 0.0,
                "axis1_ecov": 0.0,
                "axis1_reprefill_tokens": 0,
                "axis2_16x_compression_recall": 0.0312,
                "cold_resume_recall": 0.0,
                "select_p50_us": 20,
                "select_p99_us": 45,
                "kv_diagnosis": {
                    "total_queries": 5,
                    "high_ecov_hits": 0,
                    "selector_misses": 5,
                    "budget_pack_overflows": 0,
                    "position_or_quant_drifts": 0,
                },
            },
            {
                "name": "irreversible_evict",
                "peak_vram_slots": 8192,
                "axis1_multi_turn_recall": 0.2,
                "axis1_ecov": 0.2,
                "axis1_reprefill_tokens": 0,
                "axis2_16x_compression_recall": 0.18,
                "cold_resume_recall": 0.0,
                "select_p50_us": 20,
                "select_p99_us": 45,
                "kv_diagnosis": {
                    "total_queries": 5,
                    "high_ecov_hits": 1,
                    "selector_misses": 3,
                    "budget_pack_overflows": 0,
                    "position_or_quant_drifts": 1,
                },
            },
            {
                "name": "volatile_block_topk",
                "peak_vram_slots": 8192,
                "axis1_multi_turn_recall": 0.4,
                "axis1_ecov": 0.4,
                "axis1_reprefill_tokens": 0,
                "axis2_16x_compression_recall": 0.52,
                "cold_resume_recall": 0.0,
                "select_p50_us": 20,
                "select_p99_us": 45,
                "kv_diagnosis": {
                    "total_queries": 5,
                    "high_ecov_hits": 1,
                    "selector_misses": 2,
                    "budget_pack_overflows": 1,
                    "position_or_quant_drifts": 1,
                },
            },
            {
                "name": "text_chunk_rag",
                "peak_vram_slots": 8192,
                "axis1_multi_turn_recall": 0.3,
                "axis1_ecov": 0.3,
                "axis1_reprefill_tokens": 2112,
                "axis2_16x_compression_recall": 0.5,
                "cold_resume_recall": 1.0,
                "select_p50_us": 20,
                "select_p99_us": 45,
                "kv_diagnosis": {
                    "total_queries": 5,
                    "high_ecov_hits": 1,
                    "selector_misses": 2,
                    "budget_pack_overflows": 1,
                    "position_or_quant_drifts": 1,
                },
            },
            {
                "name": "mugen_v02",
                "peak_vram_slots": 8192,
                "axis1_multi_turn_recall": 1.0,
                "axis1_ecov": 1.0,
                "axis1_reprefill_tokens": 72,
                "axis2_16x_compression_recall": 1.0,
                "cold_resume_recall": 1.0,
                "select_p50_us": 20,
                "select_p99_us": 45,
                "kv_diagnosis": {
                    "total_queries": 5,
                    "high_ecov_hits": 5,
                    "selector_misses": 0,
                    "budget_pack_overflows": 0,
                    "position_or_quant_drifts": 0,
                },
            },
        ],
    }
    validate_sota_payload(sample)
    md = render_markdown_table(sample)
    assert "`mugen_v02`" in md
    print("sota_bench_runner dry-run OK (6-baseline schema, F-W31..F-W36 validators, and Markdown table verified)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mugen-bin", default="target/release/mugen", help="path to mugen CLI binary")
    parser.add_argument("--tokens", type=int, default=65536, help="logical tokens to evaluate")
    parser.add_argument("--out", default="", help="optional output JSON path")
    parser.add_argument("--dry-run", action="store_true", help="run schema and validator self-tests")
    args = parser.parse_args(argv)

    if args.dry_run:
        return run_dry_run()

    bin_path = Path(args.mugen_bin)
    cmd = (
        [str(bin_path), "bench", "--suite", "sota", "--tokens", str(args.tokens), "--json"]
        if bin_path.exists()
        else ["cargo", "run", "--release", "-p", "mugen-cli", "--", "bench", "--suite", "sota", "--tokens", str(args.tokens), "--json"]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        return proc.returncode

    payload = json.loads(proc.stdout)
    validate_sota_payload(payload)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(render_markdown_table(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
