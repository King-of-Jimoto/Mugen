# Mugen 3-OS CI, MSRV 1.80 & C11 FFI Verification Specification

ローカルおよび CI マトリクス（Linux / macOS / Windows）で実行する品質ゲート仕様です。単一コマンドでのローカル検証は `rustup toolchain install 1.80.0 --profile minimal` を導入の上、`bash scripts/verify_ci_gates.sh` で実行できます（オフライン環境では `MUGEN_SKIP_MSRV_CHECK=1` で MSRV ツールチェイン検査のみ明示スキップ可能）。

## GitHub Actions ワークフロー定義テンプレート

リポジトリの Actions ワークフローとして有効化する際は、以下を配置してください。

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

permissions:
  contents: read

jobs:
  test-3os:
    name: Rust Suite (${{ matrix.os }})
    runs-on: ${{ matrix.os }}
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest, macos-latest, windows-latest]
    steps:
      - uses: actions/checkout@v4
      - uses: dtolnay/rust-toolchain@stable
        with:
          components: rustfmt, clippy
      - run: cargo fmt --all -- --check
      - run: cargo clippy --workspace --all-targets -- -D warnings
      - run: cargo test --workspace --all-targets

  msrv-and-c11-ffi:
    name: MSRV 1.80 & C11 FFI Gate
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: dtolnay/rust-toolchain@1.80.0
      - uses: dtolnay/rust-toolchain@stable
        with:
          components: rustfmt, clippy
      - run: bash scripts/verify_ci_gates.sh
```
