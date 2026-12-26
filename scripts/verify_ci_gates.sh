#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# MSRV 1.80.0 gate (Devin D19)
if cargo +1.80.0 --version >/dev/null 2>&1; then
  cargo +1.80.0 check --workspace --all-targets
elif [[ "${MUGEN_SKIP_MSRV_CHECK:-0}" == "1" ]]; then
  echo "WARN: Rust 1.80.0 toolchain not installed; skipping MSRV check because MUGEN_SKIP_MSRV_CHECK=1" >&2
else
  echo "ERROR: Rust 1.80.0 toolchain is required to verify MSRV (install via 'rustup toolchain install 1.80.0 --profile minimal' or set MUGEN_SKIP_MSRV_CHECK=1 in offline sandboxes)." >&2
  exit 1
fi

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets
cargo build --release --workspace

# Unpredictable private temp directory via mktemp -d + trap cleanup (Devin D20)
TMP_ADAPTER_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mugen_adapter_gate.XXXXXX")"
trap 'rm -rf "${TMP_ADAPTER_DIR}"' EXIT

TARGET_DIR="${CARGO_TARGET_DIR:-target}"
UNAME_S="$(uname -s)"
if [[ "${UNAME_S}" == "Darwin" ]]; then
  PLATFORM_LINK_FLAGS="-lpthread -lm"
else
  PLATFORM_LINK_FLAGS="-lpthread -ldl -lm"
fi

# Verify C11 adapter in both debug-assertions build and -O2 -DNDEBUG release build (Devin D13, F-W38)
gcc -std=c11 -Wall -Wextra -Werror -pedantic \
  -Iinclude examples/llama_cpp_adapter.c \
  "${TARGET_DIR}/release/libmugen_ffi.a" ${PLATFORM_LINK_FLAGS} \
  -o "${TMP_ADAPTER_DIR}/llama_cpp_adapter_dbg"
"${TMP_ADAPTER_DIR}/llama_cpp_adapter_dbg"

gcc -std=c11 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -Iinclude examples/llama_cpp_adapter.c \
  "${TARGET_DIR}/release/libmugen_ffi.a" ${PLATFORM_LINK_FLAGS} \
  -o "${TMP_ADAPTER_DIR}/llama_cpp_adapter_rel"
"${TMP_ADAPTER_DIR}/llama_cpp_adapter_rel"

# Verify C++17 llama.cpp RAII controller & SSD session E2E harness in debug and -O2 -DNDEBUG (F-W37)
g++ -std=c++17 -Wall -Wextra -Werror -pedantic \
  -Iinclude examples/llamacpp_e2e_harness.cpp \
  "${TARGET_DIR}/release/libmugen_ffi.a" ${PLATFORM_LINK_FLAGS} \
  -o "${TMP_ADAPTER_DIR}/llamacpp_e2e_harness_dbg"
"${TMP_ADAPTER_DIR}/llamacpp_e2e_harness_dbg"

g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -Iinclude examples/llamacpp_e2e_harness.cpp \
  "${TARGET_DIR}/release/libmugen_ffi.a" ${PLATFORM_LINK_FLAGS} \
  -o "${TMP_ADAPTER_DIR}/llamacpp_e2e_harness_rel"
"${TMP_ADAPTER_DIR}/llamacpp_e2e_harness_rel"

# Verify Python harnesses & SOTA 4-Axis quantitative regression gate (F-W25, F-W36, F-W39)
python3 examples/yarn_direct_context_probe.py --dry-run
python3 examples/sota_bench_runner.py --dry-run
python3 examples/run_3family_gguf_suite.py --dry-run

SOTA_JSON_OUT="${TMP_ADAPTER_DIR}/sota_gate_32k.json"
python3 examples/sota_bench_runner.py \
  --mugen-bin "${TARGET_DIR}/release/mugen" \
  --tokens 32768 \
  --out "${SOTA_JSON_OUT}" >/dev/null

python3 - "${SOTA_JSON_OUT}" << 'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)

window = int(data["window"])
by_name = {p["name"]: p for p in data["profiles"]}
mugen = by_name["mugen_v02"]
assert int(mugen["peak_vram_slots"]) <= window, "F-W31 slot ceiling exceeded"
assert float(mugen["axis1_multi_turn_recall"]) >= 0.95, "F-W32 Axis 1 recall regression"
assert float(mugen["axis2_16x_compression_recall"]) >= 0.85, "F-W33 Axis 2 16x recall regression"
assert float(mugen["cold_resume_recall"]) == 1.0, "F-W35 cold-resume survival regression"

think_by_pol = {p["policy"]: p for p in data["axis3_think_ablation"]}
assert int(think_by_pol["mugen_think_hysteresis"]["post_think_flips"]) == 0, "F-W34 post-</think> flip regression"
assert bool(think_by_pol["mugen_think_hysteresis"]["mid_think_discovery_recalled"]), "F-W34 mid-think discovery lost"
print(f"F-W39 SOTA regression gate ok: slots={mugen['peak_vram_slots']}/{window}, axis1={mugen['axis1_multi_turn_recall']:.4f}, axis2_16x={mugen['axis2_16x_compression_recall']:.4f}")
PY

DIRECT_JSON_OUT="${TMP_ADAPTER_DIR}/direct_gate_64k.json"
"${TARGET_DIR}/release/mugen" bench --suite direct --tokens 65536 --json > "${DIRECT_JSON_OUT}"

python3 - "${DIRECT_JSON_OUT}" << 'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    d = json.load(fh)

assert d["suite"] == "direct", "F-D24 suite tag mismatch"
el = d["elastic_direct"]
assert int(el["elastic_evictions_within_window"]) == 0, "F-D01/F-D24 elastic evictions inside W must be 0"
assert int(el["elastic_direct_tokens_no_evict"]) > int(el["fixed_direct_tokens_no_evict"]), "F-D01 elastic window not expanded"
assert int(el["peak_vram_slots"]) <= int(d["window"]), "F-D24 slot bound exceeded"

lz = d["lazy_524k"]
assert int(lz["lazy_rope_table_bytes"]) == 0, "F-D08 upfront 524k RoPE bytes must be 0"
assert int(lz["startup_524k_us"]) < 25000, "F-D08 524k lazy startup exceeded 25ms"

kvq = d["kv_quant_1gib_window"]
assert int(kvq["q4_0_slots"]) > 3 * int(kvq["fp16_slots"]), "F-D15 Q4_0 window expansion < 3x"

cio = d["coalesced_ssd_io"]
assert int(cio["coalesced_spans_issued"]) == 1, "F-D21/F-D24 contiguous pages must coalesce into 1 span"
assert float(cio["speedup"]) > 1.5, "F-D23/F-D25 coalesced I/O speedup regression"
print(
    f"F-D24/F-D25 Direct-Read gate ok: zero_evict_window={el['elastic_direct_tokens_no_evict']}/{d['window']}, "
    f"524k_startup={lz['startup_524k_us']}us, q4_1gib_slots={kvq['q4_0_slots']}, coalesced_speedup={cio['speedup']:.2f}x"
)
PY

# Verify Billion-Token Suite v0.4 quantitative regression gate (F-B24, F-B25)
BILLION_JSON_OUT="${TMP_ADAPTER_DIR}/billion_gate_16k.json"
"${TARGET_DIR}/release/mugen" bench --suite billion --pages 16384 --json > "${BILLION_JSON_OUT}"

python3 - "${BILLION_JSON_OUT}" << 'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    b = json.load(fh)

assert b["suite"] == "billion", "F-B24 suite tag mismatch"
assert int(b["page_tokens_1m_window"]) == 512, "F-B01/F-B24 1M window auto page_tokens must be 512"
assert int(b["max_direct_kv_mirror_tokens"]) == 4_194_304, "F-B05/F-B24 4Mi snapshot cap mismatch"
assert bool(b["df_non_saturated"]) is True, "F-B06/F-B24 Count-Min DF saturated at 100k pages"
assert float(b["df_rare_idf_weight"]) > float(b["df_common_idf_weight"]) * 5.0, "F-B09/F-B24 rare IDF degraded"
assert float(b["hierarchical_recall_at_1_pct"]) == 100.0, "F-B13/F-B24 hierarchical Recall@1 < 100%"
assert int(b["resident_soa_bytes_per_page"]) <= 96, "F-B16/F-B24 resident SoA > 96 B/page"
assert float(b["extrapolated_1b_tokens_mib"]) < 200.0, "F-B17/F-B24 1B-token extrapolated RAM >= 200 MiB"
assert float(b["checkpoint_resume_speedup"]) > 5.0, "F-B23/F-B24 selector.mgidx cold-load speedup <= 5x"
print(
    f"F-B24/F-B25 Billion-Token gate ok: page_tokens_1m={b['page_tokens_1m_window']}, "
    f"soa={b['resident_soa_bytes_per_page']}B/page (1B={b['extrapolated_1b_tokens_mib']:.1f}MiB), "
    f"hier_p50={b['hierarchical_p50_ms']:.3f}ms ({b['hierarchical_speedup']:.1f}x vs linear), "
    f"recall@1={b['hierarchical_recall_at_1_pct']:.1f}%, ckpt_speedup={b['checkpoint_resume_speedup']:.1f}x"
)
PY
