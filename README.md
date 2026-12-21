# Mugen

## 1. ビルド

必要環境: Rust `1.80` 以上（外部クレート依存なし）、C11 / C++17 コンパイラ（FFI・`llama.cpp` 利用時）

```bash
cargo build --release --workspace
```

生成物:
- `target/release/mugen`: SSD セッション管理 CLI
- `target/release/libmugen_ffi.a`（Windows: `mugen_ffi.lib`）および共有ライブラリ: C11 / C++17 リンク用ライブラリ

## 2. `llama.cpp`（`.gguf`）での使い方

### ビルド

```bash
cargo build --release -p mugen-ffi

# 旧版 llama.cpp (llama_kv_self_seq_rm API) の場合は -DMUGEN_LLAMA_LEGACY_KV_API=ON を追加
cmake -S integrations/llamacpp -B build_llama \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp
cmake --build build_llama --config Release -j
```

### 実行とセッション再開

```bash
# テキストファイルを取り込みながら SSD セッション (./my_session) に保存して応答生成
./build_llama/mugen_llama_cli \
  --model /path/to/model.gguf \
  --session ./my_session \
  --ingest-file ./long_document.txt \
  --prompt "冒頭に記載された要件を要約してください。"

# 同じ --session を指定して前回の続きから再開
./build_llama/mugen_llama_cli \
  --model /path/to/model.gguf \
  --session ./my_session \
  --prompt "先ほどの要件をもとに手順を3つ挙げてください。"
```

### 主なオプション (`mugen_llama_cli`)

| オプション | 説明 | 既定値 |
| :--- | :--- | :--- |
| `--model`, `-m <path>` | GGUF モデルパス（必須） | — |
| `--session`, `-s <dir>` | 永続 SSD セッションディレクトリ（省略時はメモリのみ） | — |
| `--system <text>` | Zone 0 に常駐させるシステムプロンプト | — |
| `--ingest-file <path>` | 1 MiB チャンクでストリーミング取り込みする UTF-8 ファイル | — |
| `--prompt`, `-p <text>` | ユーザープロンプト | — |
| `--max-tokens`, `-n <N>` | 最大生成トークン数 | `256` |
| `--w-pin <N>` | Zone 0（常駐アンカー）スロット数 | `256` |
| `--w-swap <N>` | Zone 1（過去ページ動的マウント）スロット数 | `5888` |
| `--w-ring <N>` | Zone 2（直近スライディングリング）スロット数 | `2048` |
| `--page-tokens <N>` | 1 ページあたりのトークン数（32 以上の 2 の冪） | `64` |
| `--quant <type>` | Warm KV 量子化形式（`fp16`, `bf16`, `q8_0`, `q4_0`） | `q8_0` |
| `--head-dim <N>` | ヘッド次元数の手動上書き | 自動検出 |
| `--rope-freq-base <F>` | RoPE base ($\theta$) の上書き | モデル設定 |
| `--rope-freq-scale <F>` | RoPE 周波数スケールの上書き | モデル設定 |
| `--allow-yarn-redecode-fallback` | 非単位シフト倍率モデルで Zone 2 再デコード方式を許可 | 無効 |
| `--ngl <N>` | GPU オフロード層数 | `99` |
| `--temp <F>` | サンプリング温度（`<= 0` で Greedy） | `0.0` |

## 3. `mugen` CLI の使い方

すべてのサブコマンドで `--json` による JSON 出力に対応しています。

```bash
# セッションディレクトリの事前初期化（省略可: 推論開始時にも自動作成されます）
./target/release/mugen init ./my_session \
  --layers 32 --kv-heads 8 --head-dim 128 --page-tokens 64 --quant q8_0

# セッション状態の確認（総ページ数・Warm/Cold ページ数・未退避リング末尾トークン数）
./target/release/mugen inspect ./my_session

# マニフェスト・KV ブロック・トークン WAL・リング末尾の CRC32C / 整合性検証
./target/release/mugen verify ./my_session

# Warm KV 容量上限（バイト）を指定したオフライン GC・コンパクション
./target/release/mugen gc ./my_session --max-warm-bytes 1073741824

# 既存セッションを別ディレクトリへフォーク
./target/release/mugen fork ./my_session ./my_session_branch

# 想起・量子化ベンチマークの実行
./target/release/mugen bench --tokens 262144
```

## 4. C++17 からの利用 (`include/mugen_llamacpp.hpp`)

`include/` をインクルードパスに追加し、`libmugen_ffi` をリンクします。

```cpp
#include "mugen_llamacpp.hpp"

mugen_config_c_t cfg{};
mugen_default_config(&cfg);

mugen::llamacpp::LlamaBackendCallbacks cb{};
cb.decode_tokens_at_positions = [&](const uint32_t* toks, const int32_t* pos, uint32_t n, bool logit) {
    // pos[i] を指定して llama_decode(ctx, batch) を実行
    return true;
};
cb.kv_seq_rm = [&](int32_t seq, int32_t p0, int32_t p1) {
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

// ターン開始: 関連過去ページを Zone 1 にマウントし、プロンプトを Zone 2 で decode
auto prompt_piece_lens = mugen::llamacpp::align_token_pieces_to_source_bytes(
    prompt_utf8.data(), prompt_utf8.size(), raw_prompt_pieces);
ctrl.prepare_turn_and_decode_prompt(prompt_tokens, prompt_piece_lens, prompt_utf8);

// 生成ループ: 1 トークンずつ通知（境界到達時は自動的に Zone 1 を再パック）
auto step = ctrl.step_generated_token(sampled_token, piece_utf8);
```

## 5. C11 FFI からの利用 (`include/mugen.h`)

```c
#include "mugen.h"

mugen_config_c_t cfg;
mugen_default_config(&cfg);

uint8_t weights_hash[16] = {0};
mugen_engine_t *eng = NULL;
mugen_status_t st = mugen_engine_open_session(
    &cfg, "./my_session", weights_hash, vocab_hash, &eng);

/* 任意の外部ページセレクタを登録する場合 */
mugen_selector_vtable_t vtable = {
    .user_ctx        = my_ctx,
    .on_page_evicted = my_on_page_evicted,
    .select_mounts   = my_select_mounts,
};
mugen_engine_register_selector(eng, vtable);

/* トークン投入とフラッシュ・破棄 */
uint32_t evicted = 0, shifted = 0;
mugen_step_ring_with_token_texts(
    eng, tokens, token_utf8_lens, n_tokens, utf8_bytes, utf8_len, &evicted, &shifted);
mugen_engine_flush_session(eng);
mugen_engine_destroy(eng);
```

## 6. テスト

```bash
bash scripts/verify_ci_gates.sh
```
