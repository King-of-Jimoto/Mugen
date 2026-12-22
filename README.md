# Mugen

固定物理 KV ウィンドウ $O(W)$ と NVMe SSD 階層化ストレージ（Zone 0 常駐アンカー / Zone 1 ハイブリッド動的想起 / Zone 2 スライディングリング）により、外部クレート依存ゼロの Pure Rust（`mugen-core`: `#![forbid(unsafe_code)]`, MSRV `1.80`）と無改造 `llama.cpp`（C11 / C++17）上で超長文脈・永続マルチターン推論を実現する Virtual KV & Context OS です。

## 1. アーキテクチャ特徴と 4 大競合陣営との比較

詳細な実測値・アブレーション・適用境界は [`docs/SOTA_BENCHMARK_REPORT.md`](docs/SOTA_BENCHMARK_REPORT.md) を参照してください。

| 手法カテゴリ | 物理 KV スロット | クエリシフト可逆性 | 語彙重複ゼロ意味想起 | `<think>` 振動抑制 | プロセス再起動耐性 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 不可逆 KV 間引き (`SnapKV` / `TOVA`) | 固定 $O(W)$ | 不可（破棄済み KV 消失） | Attention 重みのみ | 非対応 | なし（0%） |
| 揮発 RAM ブロック選択 (`Quest` / `InfLLM`) | 固定 $O(W)$（RAM 非有界） | RAM 上限内のみ可逆 | Block Key 内積 | ステップ毎振動あり | なし（0%） |
| 外部テキスト RAG (`BM25 + Vector DB`) | 固定 $O(W)$ | 可逆（毎回 Re-Prefill） | 外部 Embedding 必須 | ターン開始時固定 | あり（Re-Prefill 大） |
| 分散サービング KV (`vLLM` / `Mooncake`) | 要求長比例 $O(L)$ | Prefix 一致時のみ | 想起機構なし | 静的 Prefix のみ | バックエンド依存 |
| **Mugen v0.2** | **固定 $O(W)$ (`5,648 <= 8,192`)** | **完全可逆（100.00%）** | **128-bit Pre-RoPE Key `SimHash` + オンライン IDF + UTF-8 3-gram** | **`<think>` 限定ヒステリシス（終了後フリップ `0` 回）** | **CRC32C 永続 `.mgidx`（256k 時 `240.94x` 短縮）** |

## 2. ビルド

必要環境: Rust `1.80` 以上（外部クレート依存なし）、C11 / C++17 コンパイラ（FFI・`llama.cpp` 利用時）

```bash
cargo build --release --workspace
```

生成物:
- `target/release/mugen`: SSD セッション管理・4 軸 SOTA ベンチマーク CLI
- `target/release/libmugen_ffi.a`（Windows: `mugen_ffi.lib`）および共有ライブラリ: C11 / C++17 リンク用ライブラリ

## 3. `llama.cpp`（`.gguf`）での使い方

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
# テキストファイルを取り込みながら SSD セッション (./my_session) に保存し、テレメトリ JSON も出力
./build_llama/mugen_llama_cli \
  --model /path/to/model.gguf \
  --session ./my_session \
  --ingest-file ./long_document.txt \
  --prompt "冒頭に記載された要件を要約してください。" \
  --telemetry-json ./turn1_telemetry.json

# 同じ --session を指定して前回の続きからコールド再開
./build_llama/mugen_llama_cli \
  --model /path/to/model.gguf \
  --session ./my_session \
  --prompt "先ほどの要件をもとに手順を3つ挙げてください。" \
  --telemetry-json ./turn2_telemetry.json
```

### 主なオプション (`mugen_llama_cli`)

| オプション | 説明 | 既定値 |
| :--- | :--- | :--- |
| `--model`, `-m <path>` | GGUF モデルパス（必須） | — |
| `--session`, `-s <dir>` | 永続 SSD セッションディレクトリ（省略時はメモリのみ） | — |
| `--system <text>` | Zone 0 に常駐させるシステムプロンプト | — |
| `--ingest-file <path>` | 1 MiB チャンクでストリーミング取り込みする UTF-8 ファイル | — |
| `--prompt`, `-p <text>` | ユーザープロンプト | — |
| `--telemetry-json <path>` | TTFT・LCP 節約トークン・`<think>` 再パック統計・RSS を JSON 保存 | — |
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
| `--temp <F>` | サンプリング温度（0 以下で Greedy） | `0.0` |

## 4. `mugen` CLI の使い方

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

# 標準 Needle / 量子化 KL ベンチマークの実行
./target/release/mugen bench --tokens 262144

# 4 軸・6 ベースライン SOTA 比較スイート & KVDiagnosis 分類器の実行
./target/release/mugen bench --suite sota --tokens 262144 --json
```

## 5. C++17 からの利用 (`include/mugen_llamacpp.hpp`)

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

// 生成ループ: 1 トークンずつ通知（<think> 区間ではヒステリシス付きで Zone 1 を動的更新）
auto step = ctrl.step_generated_token(sampled_token, piece_utf8);

// セッションテレメトリ JSON の取得
std::string telemetry_json = ctrl.telemetry().to_json();
```

## 6. C11 FFI からの利用 (`include/mugen.h`)

```c
#include "mugen.h"

mugen_config_c_t cfg;
mugen_default_config(&cfg);

uint8_t weights_hash[16] = {0};
mugen_engine_t *eng = NULL;
mugen_status_t st = mugen_engine_open_session(
    &cfg, "./my_session", weights_hash, vocab_hash, &eng);

/* 任意の外部ページセレクタを登録する場合（<think> ヒステリシス・候補サニタイズ自動適用） */
mugen_selector_vtable_t vtable = {
    .user_ctx        = my_ctx,
    .on_page_evicted = my_on_page_evicted,
    .select_mounts   = my_select_mounts,
};
mugen_engine_register_selector(eng, vtable);

/* オプション: 検索層 Pre-RoPE Key/Query プローブの供給 */
mugen_set_query_key_probe(eng, retrieval_layer_idx, k_or_q_pre_floats, n_floats);

/* トークン投入とフラッシュ・破棄 */
uint32_t evicted = 0, shifted = 0;
mugen_step_ring_with_token_texts(
    eng, tokens, token_utf8_lens, n_tokens, utf8_bytes, utf8_len, &evicted, &shifted);
mugen_engine_flush_session(eng);
mugen_engine_destroy(eng);
```

## 7. テスト・CI 回帰ゲート

```bash
bash scripts/verify_ci_gates.sh
```
