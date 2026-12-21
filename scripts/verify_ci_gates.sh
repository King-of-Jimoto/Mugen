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
cargo build --release -p mugen-ffi

# Unpredictable private temp directory via mktemp -d + trap cleanup (Devin D20)
TMP_ADAPTER_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mugen_adapter_gate.XXXXXX")"
trap 'rm -rf "${TMP_ADAPTER_DIR}"' EXIT

TARGET_DIR="${CARGO_TARGET_DIR:-target}"

# Verify C11 adapter in both debug-assertions build and -O2 -DNDEBUG release build (Devin D13)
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

# Verify C++17 llama.cpp RAII controller & SSD session E2E harness in debug and -O2 -DNDEBUG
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
