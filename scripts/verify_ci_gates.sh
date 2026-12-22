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

# Verify C11 adapter in both debug-assertions build and -O2 -DNDEBUG release build (Devin D13, F-W38)
gcc -std=c11 -Wall -Wextra -Werror -pedantic \
  -Iinclude examples/llama_cpp_adapter.c \
  "${TARGET_DIR}/release/libmugen_ffi.a" -lpthread -ldl -lm \
  -o "${TMP_ADAPTER_DIR}/llama_cpp_adapter_dbg"
"${TMP_ADAPTER_DIR}/llama_cpp_adapter_dbg"

gcc -std=c11 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -Iinclude examples/llama_cpp_adapter.c \
  "${TARGET_DIR}/release/libmugen_ffi.a" -lpthread -ldl -lm \
  -o "${TMP_ADAPTER_DIR}/llama_cpp_adapter_rel"
"${TMP_ADAPTER_DIR}/llama_cpp_adapter_rel"

# Verify C++17 llama.cpp RAII controller & SSD session E2E harness in debug and -O2 -DNDEBUG (F-W37)
g++ -std=c++17 -Wall -Wextra -Werror -pedantic \
  -Iinclude examples/llamacpp_e2e_harness.cpp \
  "${TARGET_DIR}/release/libmugen_ffi.a" -lpthread -ldl -lm \
  -o "${TMP_ADAPTER_DIR}/llamacpp_e2e_harness_dbg"
"${TMP_ADAPTER_DIR}/llamacpp_e2e_harness_dbg"

g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -Iinclude examples/llamacpp_e2e_harness.cpp \
  "${TARGET_DIR}/release/libmugen_ffi.a" -lpthread -ldl -lm \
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
