# Mugen

固定物理 KV ウィンドウ $O(W)$ と NVMe SSD 階層化ストレージ（Zone 0 常駐アンカー / Zone 1 ハイブリッド動的想起 / Zone 2 弾性スライディングリング）により、外部クレート依存ゼロの Pure Rust（`mugen-core`: `#![forbid(unsafe_code)]`, MSRV `1.80`）と無改造 `llama.cpp`（C11 / C++17）上で超長文脈・永続マルチターン推論を実現する Virtual KV & Context OS です。

## 1. アーキテクチャ特徴と 4 大競合陣営との比較

詳細な実測値・アブレーション・適用境界は [`docs/SOTA_BENCHMARK_REPORT.md`](docs/SOTA_BENCHMARK_REPORT.md) を参照してください（比較手法のスコアは簡易モデルによる推定値を含み、各実装の実測ではありません）。

| 手法カテゴリ | 物理 KV スロット | クエリシフト可逆性 | 語彙重複ゼロ意味想起 | `<think>` 振動抑制 | プロセス再起動耐性 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 不可逆 KV 間引き (`SnapKV` / `TOVA`) | 固定 $O(W)$ | 不可（破棄済み KV 消失） | Attention 重みのみ | 非対応 | なし（0%） |
| 揮発 RAM ブロック選択 (`Quest` / `InfLLM`) | 固定 $O(W)$（RAM 非有界） | RAM 上限内のみ可逆 | Block Key 内積 | ステップ毎振動あり | なし（0%） |
| 外部テキスト RAG (`BM25 + Vector DB`) | 固定 $O(W)$ | 可逆（毎回 Re-Prefill） | 外部 Embedding 必須 | ターン開始時固定 | あり（Re-Prefill 大） |
| 分散サービング KV (`vLLM` / `Mooncake`) | 要求長比例 $O(L)$ | Prefix 一致時のみ | 想起機構なし | 静的 Prefix のみ | バックエンド依存 |
| **Mugen v0.3** | **固定 $O(W)$（短中距離は `99.80%` 弾性直読み・524k 遅延初期化 `0 B`）** | **完全可逆（100.00%・合体 SSD I/O `17.55x`）** | **128-bit Pre-RoPE Key `SimHash` + オンライン IDF + UTF-8 3-gram** | **`<think>` 限定ヒステリシス（終了後フリップ `0` 回）** | **ゼロ再計算 Direct-KV スナップショット（`0` decode）+ CRC32C `.mgidx`（256k 時 `240.94x` 短縮）** |

## 2. ビルド

必要環境: Rust `1.80` 以上（外部クレート依存なし）、C11 / C++17 コンパイラ（FFI・`llama.cpp` 利用時）

```bash
cargo build --release --workspace
```

生成物:
- `target/release/mugen`: SSD セッション管理・4 軸 SOTA / v0.3 Direct-Read ベンチマーク CLI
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
# テキストファイルを取り込みながら SSD セッション (./my_session) に保存（終了時に Direct-KV スナップショットも自動保存）
./build_llama/mugen_llama_cli \
  --model /path/to/model.gguf \
  --session ./my_session \
  --ingest-file ./long_document.txt \
  --prompt "冒頭に記載された要件を要約してください。" \
  --telemetry-json ./turn1_telemetry.json

# 同じ --session を指定してゼロ再計算 Direct-KV 復元（または不一致時自動 .mgring フォールバック）でコールド再開
./build_llama/mugen_llama_cli \
  --model /path/to/model.gguf \
  --session ./my_session \
  --prompt "先ほどの要件をもとに手順を3つ挙げてください。" \
  --telemetry-json ./turn2_telemetry.json

# v0.3 直読み最大化モード: KV 量子化 + Flash Attention + YaRN + VRAM 予算からの自動ウィンドウ計算
./build_llama/mugen_llama_cli \
  --model /path/to/model.gguf \
  --session ./my_direct_session \
  --cache-type-k q8_0 --cache-type-v q4_0 --flash-attn on \
  --rope-scaling yarn --yarn-factor 4.0 --yarn-orig-ctx 32768 \
  --kv-budget-mib 1024 --direct-first \
  --ingest-file ./large_repo.txt \
  --prompt "全体の依存関係グラフを整理してください。"
```

### 主なオプション (`mugen_llama_cli`)

| オプション | 説明 | 既定値 |
| :--- | :--- | :--- |
| `--model`, `-m <path>` | GGUF モデルパス（必須） | — |
| `--session`, `-s <dir>` | 永続 SSD セッションディレクトリ（省略時はメモリのみ） | — |
| `--system <text>` | Zone 0 に常駐させるシステムプロンプト | — |
| `--ingest-file <path>` | 1 MiB チャンクでストリーミング取り込みする UTF-8 ファイル | — |
| `--prompt`, `-p <text>` | ユーザープロンプト | — |
| `--telemetry-json <path>` | TTFT・Direct-KV 復元トークン・LCP 節約・`<think>` 統計・RSS を JSON 保存 | — |
| `--max-tokens`, `-n <N>` | 最大生成トークン数 | `256` |
| `--w-pin <N>` | Zone 0（常駐アンカー）スロット数 | `256` |
| `--w-swap <N>` | Zone 1（過去ページ動的マウント）スロット数 | `5888` |
| `--w-ring <N>` | Zone 2（直近スライディングリング）スロット数（`524288` 以上も遅延初期化対応） | `2048` |
| `--page-tokens <N>` | 1 ページあたりのトークン数（32 以上の 2 の冪） | `64` |
| `--quant <type>` | Mugen Warm KV 量子化形式（`fp16`, `bf16`, `q8_0`, `q4_0`） | `q8_0` |
| `--cache-type-k`, `-ctk <type>` | `llama.cpp` 物理 K キャッシュ型（`f16`, `bf16`, `q8_0`, `q4_0`） | `f16` |
| `--cache-type-v`, `-ctv <type>` | `llama.cpp` 物理 V キャッシュ型（`f16`, `bf16`, `q8_0`, `q4_0`） | `f16` |
| `--flash-attn`, `-fa <mode>` | Flash Attention 設定（`auto`, `on`, `off`） | `auto` |
| `--kv-budget-mib <MiB>` | 指定 KV VRAM 予算（MiB）と K/V 型から物理ウィンドウ $W$ を自動算出 | — |
| `--direct-first` | `--kv-budget-mib` 内で直読みリング容量を最大化し弾性スロット借用を有効化 | 無効 |
| `--no-elastic-direct` | Zone 0/1 未使用スロットの Zone 2 弾性直読み借用を無効化 | 無効（借用有効） |
| `--no-kv-snapshot` | セッション終了時のゼロ再計算 Direct-KV スナップショット保存・復元を無効化 | 無効（自動保存有効） |
| `--head-dim <N>` | ヘッド次元数の手動上書き | 自動検出 |
| `--rope-freq-base <F>` | RoPE base ($\theta$) の上書き | モデル設定 |
| `--rope-freq-scale <F>` | RoPE 周波数スケールの上書き | モデル設定 |
| `--rope-scaling <mode>` | RoPE スケーリング方式（`unspecified`, `none`, `linear`, `yarn`） | `unspecified` |
| `--yarn-factor <F>` | YaRN 文脈拡張倍率（指定時は `freq_scale = 1 / F` を自動同期） | モデル設定 |
| `--yarn-orig-ctx <N>` | YaRN 事前学習時の元コンテキスト長 | モデル設定 |
| `--yarn-ext-factor <F>` | YaRN 外挿ミックス係数 | モデル設定 |
| `--yarn-attn-factor <F>` | YaRN Attention スケーリング係数 | モデル設定 |
| `--yarn-beta-fast <F>` | YaRN 高周波境界 `beta_fast` | `32.0` |
| `--yarn-beta-slow <F>` | YaRN 低周波境界 `beta_slow` | `1.0` |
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

# v0.3 直読み拡張スイート（弾性直読み・524k 遅延初期化・1 GiB KV 量子化窓・合体 SSD I/O）の実行
./target/release/mugen bench --suite direct --tokens 262144 --json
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
cb.kv_seq_save_file = [&](int32_t seq, const char* filepath) {
    return llama_state_seq_save_file(ctx, filepath, seq, nullptr, 0) > 0;
};
cb.kv_seq_load_file = [&](int32_t seq, const char* filepath) {
    llama_token dummy = 0;
    size_t n_tok_out = 0;
    return llama_state_seq_load_file(ctx, filepath, seq, &dummy, 1, &n_tok_out) > 0;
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

// セッション終了時のゼロ再計算 Direct-KV スナップショット保存とテレメトリ JSON 取得
ctrl.save_direct_kv_snapshot_if_supported();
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

## 8. v0.4 Billion-Token 拡張実測（`mugen bench --suite billion`）

1M ネイティブ物理ウィンドウ LLM 上で 1 億〜10 億トークン規模をサブミリ秒検索・省 RAM・サブ秒コールド再開で運用するための v0.4 拡張（Phase 18〜22: `#124`〜`#144` / `F-B01`〜`F-B25`）の実測結果です。

| 軸 | 内容 | 実測値 (`--release`) | ゲート |
| :--- | :--- | :--- | :--- |
| **1. `page_tokens` 自動調整 & Manifest v3** | 1M 窓自動サイジング + `MID3` 16Mi ページ上限 + 4Mi スナップショット | **`512 tok/page`** / **`4,194,304 tok`** 上限 | `F-B01`–`F-B05` |
| **2. `u32` Count-Min Sketch DF** | 2 行 `u32` (256K/512K) + 100k ページ非飽和 & `f64` IDF | **`common_df = 100,000`** (非飽和) / **`rare_idf = 11.107` vs `0.050`** | `F-B06`–`F-B10` |
| **3. 2 段階階層セレクタ (100 万ページ)** | 64 ページ `MacroBlock` + `K=4` Key Medoid + 有界アンカー転置 | **`p50 = 0.547 ms` / `p99 = 1.307 ms`** (線形 `54.95 ms` 比 **`100.55x`**) / **Recall@1 `100.0%`** | `F-B11`–`F-B15` |
| **4. 省 RAM オンデマンド WAL + LRU** | `84 B/page` 記述子 SoA + 合体 `TokenWal` 読込 + 16 MiB LRU | 記述子 SoA のみ `84 B/page` (`<= 96 B`) / **セレクタ全体の実測は約 `920 B/page`、10 億トークン外挿で約 `1.7 GiB`** | `F-B16`–`F-B20` |
| **5. `selector.mgidx` コールド再開** | CRC32C 保護バイナリチェックポイント + 末尾 WAL 差分再生 | **`0.401 ms`** vs WAL 再構築 `70.03 ms` (**`174.62x` 高速化**) | `F-B21`–`F-B25` |

```bash
# v0.4 Billion-Token 定量スイート（16k CI ゲート / 100万ページ検証）
./target/release/mugen bench --suite billion --pages 16384 --json
./target/release/mugen bench --suite billion --pages 1000000
```
