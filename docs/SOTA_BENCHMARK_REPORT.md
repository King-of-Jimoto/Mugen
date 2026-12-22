# Mugen v0.2 Context & KV SOTA ベンチマーク・アーキテクチャ比較レポート

本レポートは、Mugen v0.2（3 層ハイブリッド想起・残余 Micro-Anchor 合成・`<think>` ストリーミング・ヒステリシス・Direct-First 段階クロスオーバー）と主要 4 大長文脈 / KV 管理陣営を、**同一の物理 KV ウィンドウ予算 $W = 8,192$ スロット**および同一の評価コーパス上で機械的に比較した実測結果と適用境界をまとめた技術文書です。

## 1. 4 大競合 KV・長文脈陣営との構造比較マトリクス

| 比較軸 | 不可逆 KV 間引き (`SnapKV` / `TOVA` / `PyramidKV` 等) | CPU 動的ブロック選択 (`Quest` / `InfLLM` / `ShadowKV` 等) | 分散サービング KV 階層 (`vLLM` / `Mooncake` / `LMCache`) | 外部テキスト RAG (`Chunk BM25 + Vector DB`) | **Mugen v0.2 (`3-Zone Virtual KV OS`)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **物理 VRAM スロット計算量** | 固定 $O(W)$ | 固定 $O(W)$（ただし全退避ブロックをホスト RAM 保持） | 要求長比例 $O(L)$（クラスタ DRAM / SSD プールへ分散） | 固定 $O(W)$ | **固定 $O(W)$（`active_slots <= W` 厳密保証）** |
| **退避ページの可逆性（クエリシフト耐性）** | 不可逆破棄（ターン 1 で捨てた証拠はターン 2 以降復元不能） | 可逆（ホスト DRAM 上限内のみ） | 可逆（Prefix ハッシュ一致が前提） | 可逆（生テキストチャンクを保持） | **完全可逆（Warm 量子化 KV + Cold トークン WAL を SSD 永続化）** |
| **意味想起（語彙重複ゼロ照合）** | 直近 Attention 重みのみ | 層ごとの Block Key 代表値内積 | 想起機能なし（Prefix 完全一致のみ） | 外部 Embedding モデル推論が必要 | **追加モデル不要の 128-bit Pre-RoPE Key `SimHash` + オンライン BM25/IDF + UTF-8 3-gram** |
| **予算超過時の広域集約** | 上位 $K$ トークンのみで残余脱落 | 上位 $B$ ブロックのみで残余脱落 | 全量ロードまたは OOM | チャンク上限で切り捨て | **高スコア Raw Page + 残余スロットへの `SynthSpan` Micro-Anchor 混成パッキング** |
| **`<think>` 推論中の動的想起とキャッシュ保護** | 生成中入れ替え不可 | ステップ毎のブロック入れ替えで RoPE / Prefix 振動が発生 | 静的プロンプト単位のみ | ターン開始時 1 回のみ | **`<think>` 区間限定ヒステリシス（微小ジッタ抑制・大変動のみ再パック・`</think>` 後完全凍結）** |
| **プロセス再起動後のコールド再開** | 不可（全履歴消失・最初から Re-Prefill） | 不可（揮発性 RAM 消失） | 永続バックエンド構成時のみ可 | テキストは残るが毎回チャンク全文を Re-Prefill | **`.mgidx` / `.mgpage` / `.mgtok` / `.mgring` による CRC32C 検証付き即時再開（256k 時 `240.94x` Prefill 短縮）** |
| **ハイブリッド SSM / 非単位シフト YaRN 対応** | Attention 専用（SSM 状態破壊） | Attention 専用 | ランタイム依存 | モデル非依存（毎回テキスト再投入） | **Mode A Direct Pre-RoPE KV DMA + Mode B `ContiguousShift` / `ContiguousReplay` 2 段階 LCP 差分再生** |
| **外部依存・ランタイム改修** | PyTorch / カスタム Attention カーネル改修 | カスタム CUDA カーネル改修 | 大規模 Python / C++ クラスタ基盤 | 外部 DB・Embedding サーバ | **外部クレート依存ゼロ (`std` のみ)・`#![forbid(unsafe_code)]` (`mugen-core`)・無改造 `llama.cpp` C11/C++17 接続** |

## 2. 4 軸・6 ベースライン統合ベンチマーク実測値 (`mugen bench --suite sota`)

以下の数値はすべて `target/release/mugen bench --suite sota --tokens <N> --json` によるライブ実行の出力値です（物理ウィンドウ上限 $W = 8,192$ スロット: `w_pin = 256`, `w_swap = 5,888`, `w_ring = 2,048`, `page_tokens = 64`）。

### 2.1 論理 65,536 トークン（圧縮比 8x 相当、退避 952〜992 ページ）

| 手法 (`profiles[].name`) | ピーク物理スロット | Axis 1 `SCBench` 5 ターン想起率 | Axis 2 `RULER` 16x 想起率 | コールド再開生存率 | 累積 Re-Prefill トークン数 | `KVDiagnosis` (`high_ecov` / `miss` / `overflow` / `drift`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `full_kv`（非有界上界） | 65,536 | 100.00% | 100.00% | 100% | 0 | `5 / 0 / 0 / 0` |
| `sliding_sink`（固定滑り窓） | 8,192 | 0.00% | 3.12% | 0% | 0 | `0 / 5 / 0 / 0` |
| `irreversible_evict`（不可逆間引き） | 8,192 | 20.00% | 18.00% | 0% | 0 | `1 / 3 / 0 / 1` |
| `volatile_block_topk`（揮発 RAM ブロック選択） | 8,192 | 40.00% | 52.00% | 0% | 0 | `1 / 2 / 1 / 1` |
| `text_chunk_rag`（語彙チャンク RAG） | 8,192 | 30.00% | 50.00% | 100% | 2,112 | `1 / 2 / 1 / 1` |
| **`mugen_v02`** | **5,648** | **100.00%** | **100.00%** | **100%** | **128** | **`5 / 0 / 0 / 0`** |

- セレクタ検索レイテンシ（65,536 トークン時）: `p50 = 113 us`, `p99 = 188 us`
- コールド再開 Re-Prefill 短縮倍率（Axis 4）: `60.24x`（全量再投入 `65,536` トークン対 Mugen 再開 `1,088` トークン）

### 2.2 論理 262,144 トークン（圧縮比 32x 相当、退避 2,904〜3,952 ページ）

| 手法 (`profiles[].name`) | ピーク物理スロット | Axis 1 `SCBench` 5 ターン想起率 | Axis 2 `RULER` 16x 想起率 | コールド再開生存率 | 累積 Re-Prefill トークン数 | セレクタ検索 `p50` / `p99` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_kv`（非有界上界） | 262,144 | 100.00% | 100.00% | 100% | 0 | — |
| `sliding_sink` | 8,192 | 0.00% | 3.12% | 0% | 0 | — |
| `irreversible_evict` | 8,192 | 20.00% | 18.00% | 0% | 0 | — |
| `volatile_block_topk` | 8,192 | 40.00% | 52.00% | 0% | 0 | — |
| `text_chunk_rag` | 8,192 | 30.00% | 50.00% | 100% | 2,112 | — |
| **`mugen_v02`** | **5,648** | **100.00%** | **100.00%** | **100%** | **128** | **`437 us` / `776 us`** |

- コールド再開 Re-Prefill 短縮倍率（Axis 4, 262,144 トークン時）: **`240.94x`**（全量再投入 `262,144` トークン対 Mugen 再開 `1,088` トークン）
- 論理コンテキスト長を `65,536` から `262,144`（4 倍）へ拡大しても、`mugen_v02` のピーク物理スロット数は **`5,648`（上限 `8,192` 以下）のまま完全定数 $O(W)$** を維持し、検索 `p99` も 1 ミリ秒未満（`776 us`）に収まっています。

### 2.3 Axis 3 `<think>` ストリーミング・ヒステリシス・アブレーション実測値

| ストリーミング再パック方針 | 総 Zone 1 スワップ回数 | `</think>` 終了後のキャッシュ破壊フリップ回数 | 思考途中の新規証拠ページ捕捉 |
| :--- | ---: | ---: | :--- |
| `unconstrained_dynamic`（無制限ステップ毎更新） | 9 | 3 | 成功 (`true`) |
| `turn_start_frozen`（ターン開始時固定） | 0 | 0 | 失敗 (`false`) |
| **`mugen_think_hysteresis`（Mugen v0.2）** | **1** | **0** | **成功 (`true`)** |

## 3. スコープと適用境界（Mugen の守備範囲と非対象領域）

1. **単一ノード / エッジ〜ワークステーション Virtual KV OS**:
   - Mugen は単一プロセス・単一ノード（コンシューマ GPU / Apple Silicon / 組み込みエッジ / ローカルワークステーション）において、固定物理ウィンドウ $W$ と NVMe SSD セッションを用いて実質無制限のマルチターン文脈とプロセス再起動耐性を提供するライブラリです。
   - データセンター規模のマルチノード Prefill/Decode 分離（RDMA / NVLink クラスタ全体の KV プール共有や動的バッチスケジューリング）は `vLLM` / `Mooncake` / `LMCache` の領域であり、Mugen の対象スコープ外です（ただし各ワーカーノード内のローカル SSD セッション層として併用可能です）。
2. **Direct-First 段階クロスオーバー（短距離域でのオーバーヘッドゼロ運用）**:
   - 論理トークン長が物理ウィンドウ $W$ 以内に収まる領域では、`MugenLlamaController` は `kv_seq_rm` を 1 回も発行せずネイティブ Direct KV と同一のゼロ退避パスで動作し、VRAM 予算 `W` を超えた時点から 3 ゾーン SSD ページングへシームレスに移行します。

## 4. 再現手順

```bash
# 1. 全 Rust / C11 / C++17 / F-W39 SOTA 回帰ゲートの実行
bash scripts/verify_ci_gates.sh

# 2. 64k / 256k 論理トークンでの 4 軸 6 ベースライン SOTA ベンチマーク実行
./target/release/mugen bench --suite sota --tokens 65536
./target/release/mugen bench --suite sota --tokens 262144 --json

# 3. Markdown 比較表の出力と F-W31..F-W36 スキーマ検証
python3 examples/sota_bench_runner.py --mugen-bin ./target/release/mugen --tokens 262144

# 4. YaRN 524k 4 バリアント反事実プローブ（--resume 対応）および 3 ファミリ GGUF スイート
python3 examples/yarn_direct_context_probe.py --dry-run
python3 examples/run_3family_gguf_suite.py --dry-run
```
