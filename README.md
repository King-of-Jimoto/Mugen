# Mugen (無限)

**Standalone Out-of-Core Virtual KV & Infinite-Context Paging Engine for Local LLM Runtimes**

Mugen は、ローカル LLM 推論ランタイム（`llama.cpp` / GGML / カスタム Rust・C11・C++17 推論エンジン）において、**VRAM 上の物理 KV キャッシュ枠 $W$ を一定サイズ（例: `8,192` スロット）に厳密固定したまま、論理コンテキスト長 $L$ をローカルストレージ（NVMe SSD）の上限まで拡張する**独立型仮想 KV ページングエンジンです。

特定の RAG・知識エンジン（Babelea 等）からは完全に分離された**外部依存ゼロ（Pure Rust `std` のみ・MSRV `1.80`）**の単体エンジンとして動作しつつ、C-ABI セレクタ境界（`mugen_selector_vtable_t`）を介して任意の外部インデックスや知識レイヤーをプラグイン接続できます。

## 主な特徴

1. **3-Zone Virtual KV Address Space**: 物理 KV スロット $[0, W)$ を `Zone 0: Pinned Anchor`（Attention Sink + システムプロンプト常駐枠）、`Zone 1: Swap-In Window`（過去ページの動的マウント枠）、`Zone 2: Sliding Ring`（直近ストリーム枠）に分割し、何百万トークン処理しても VRAM 使用量を $O(W)$ に保ちます。
2. **永続 SSD セッションとクラッシュ耐性**: `manifest.mgidx`（アトミック置換インデックス）、`pages.mgpage`（4 KiB アライン量子化 KV ブロック）、`tokens.mgtok`（CRC32C 付き WAL）、`ring_tail.mgring`（Zone 2 未退避トークンのチェックポイント）により、プロセス再起動後も直前の会話位置・過去ページをそのまま再開できます。
3. **Zero-Patch Mode B & Direct Pre-RoPE KV Mode A**:
   - **Mode B (`llama.cpp` 無改造・即利用可能)**: 公開 `llama.h` API（`llama_decode` / `llama_memory_seq_rm` / `llama_memory_seq_add`）のみで動作し、想起ページを Zone 1 へ Mini-Prefill 再注入します。
   - **Mode A (Direct Pre-RoPE KV DMA)**: RoPE 回転適用前の $(K_{\text{pre}}, V)$ を `Q8_0` / `Q4_0` / `FP16` / `BF16` で SSD へ保存し、想起時に現在の物理スロットへオンザフライ Re-RoPE して直接 DMA 復帰します。モデル変更時は自動で Mode B へフォールバックします。
4. **ストリーミング思考境界リパック (`StreamRepackGate`)**: 生成中の `<think>` / `</think>` タグ境界・文末区切り・新規識別子を検出し、サンプリング直後・次トークン `llama_decode` 直前のタイミングで Zone 1 を安全に動的リパックします。

## クイックスタート

### 1. Rust ワークスペース（`mugen` CLI & `libmugen_ffi`）のビルド

```bash
cargo build --release --workspace
```

生成される成果物:
- `target/release/mugen`: セッション初期化・検査・整合性検証・GC・フォーク・ベンチマーク CLI
- `target/release/libmugen_ffi.a`（Linux/macOS）/ `mugen_ffi.lib`（Windows）+ shared library (`cdylib`): C11 / C++17 組み込み用 FFI ライブラリ

### 2. 実モデル（`.gguf` + `llama.cpp`）でのビルドと即実行

`integrations/llamacpp/` に、`llama.cpp` を一切パッチせずそのままリンクして無限コンテキスト＆永続 SSD セッションを実行できるスタンドアロン C++17 実行バイナリ `mugen_llama_cli` を同梱しています。

```bash
# 1) libmugen_ffi.a をリリースビルド
cargo build --release -p mugen-ffi

# 2) お手元の llama.cpp を指定して mugen_llama_cli をビルド
#    ※ 旧バージョンの llama.cpp (llama_kv_self_seq_rm API) を使う場合は
#       -DMUGEN_LLAMA_LEGACY_KV_API=ON を追加してください。
cmake -S integrations/llamacpp -B build_llama \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp
cmake --build build_llama --config Release -j

# 3) 長大テキストを取り込みながら SSD セッション (./my_session) へ永続化
./build_llama/mugen_llama_cli \
  --model /path/to/model.gguf \
  --session ./my_session \
  --ingest-file ./long_document.txt \
  --prompt "文書の最初に記載されていた設計上の制約を要約してください。"

# 4) プロセス終了後、同じ --session を指定して続きから質問（数トークンの短い会話も復元されます）
./build_llama/mugen_llama_cli \
  --model /path/to/model.gguf \
  --session ./my_session \
  --prompt "先ほどの制約を踏まえて実装手順を3ステップで示してください。"
```

### 3. `mugen` CLI による SSD セッション運用

```bash
# 新規セッションディレクトリの事前初期化（省略可: 推論開始時にも自動作成されます）
./target/release/mugen init ./my_session --layers 32 --kv-heads 8 --head-dim 128 --page-tokens 64 --quant q8_0

# セッション統計の確認（総ページ数・Warm/Cold 内訳・未退避リング末尾トークン数）
./target/release/mugen inspect ./my_session

# 全ファイルの CRC32C・WAL オフセット・署名整合性のフル検証
./target/release/mugen verify ./my_session

# Warm KV 上限を指定したオフライン GC・コンパクション（クラッシュ耐性ジャーナル付き）
./target/release/mugen gc ./my_session --max-warm-bytes 1073741824

# 既存セッションを別ブランチとして安全にフォーク
./target/release/mugen fork ./my_session ./my_session_experiment

# 262K 論理トークン / 8K 物理ウィンドウの Needle 想起＆量子化 KL ベンチマーク
./target/release/mugen bench --tokens 262144
```

### 4. 既存 C++17 アプリケーションへの組み込み (`include/mugen_llamacpp.hpp`)

ヘッダオンリーの `mugen::llamacpp::MugenLlamaController` を使うと、3 つのコールバック（`decode_tokens_at_positions`, `kv_seq_rm`, `kv_seq_add`）を渡すだけで任意の `llama.cpp` サーバーやエージェントループに Mugen を組み込めます。

```cpp
#include "mugen_llamacpp.hpp"

mugen_config_c_t cfg{};
mugen_default_config(&cfg);

mugen::llamacpp::LlamaBackendCallbacks cb{};
cb.decode_tokens_at_positions = [&](const uint32_t* toks, const int32_t* pos, uint32_t n, bool logit) {
    // llama_batch に pos[i] をセットして llama_decode(ctx, batch) を呼ぶ
    return true;
};
cb.kv_seq_rm  = [&](int32_t seq, int32_t p0, int32_t p1) {
    return llama_memory_seq_rm(llama_get_memory(ctx), seq, p0, p1);
};
cb.kv_seq_add = [&](int32_t seq, int32_t p0, int32_t p1, int32_t delta) {
    llama_memory_seq_add(llama_get_memory(ctx), seq, p0, p1, delta);
};

uint8_t weights_hash[16] = {0};
auto ctrl = mugen::llamacpp::MugenLlamaController::open_session(
    cfg, "./my_session", weights_hash, vocab_hash, std::move(cb));

ctrl.initialize_zone0_prefix(sink_tokens, system_tokens);
ctrl.restore_session_ring_tail();

// ターン開始: Zone 1 へ関連過去ページをマウントし、プロンプトを Zone 2 で decode
auto prompt_piece_lens = mugen::llamacpp::align_token_pieces_to_source_bytes(
    prompt_utf8.data(), prompt_utf8.size(), raw_prompt_pieces);
ctrl.prepare_turn_and_decode_prompt(prompt_tokens, prompt_piece_lens, prompt_utf8);

// 生成ループ: <think> / </think> 等の境界で自動的に Zone 1 を再パック
auto step = ctrl.step_generated_token(sampled_token, piece_utf8);
```

### 5. 外部セレクタ / 知識エンジンの接続 (`mugen_selector_vtable_t`)

`include/mugen.h` の `mugen_engine_register_selector`（または `ctrl.register_selector(vtable)`）に `on_page_evicted` と `select_mounts` を登録することで、Babelea 等の外部検索・知識グラフエンジンから `MUGEN_CANDIDATE_RAW_PAGE`（生 KV ページ指定）および `MUGEN_CANDIDATE_SYNTH_SPAN`（要約・状態解決済みトークン列）をハイブリッドに Zone 1 へ注入できます。

## テストと CI 検証ゲート

ローカル環境で全 Rust 単体テスト・5,000 ケース破損バイナリ Fuzz・C11 アダプタ・C++17 `llama.cpp` E2E ハーネスを一括検証できます。

```bash
bash scripts/verify_ci_gates.sh
```

## ドキュメント

- [Architecture & Technical Specification](docs/SPEC.md)
- [3-OS GitHub Actions CI Pipeline Template](docs/CI_PIPELINE.md)
