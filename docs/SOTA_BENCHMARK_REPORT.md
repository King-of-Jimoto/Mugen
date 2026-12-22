# Mugen v0.2 / v0.3 Context & Direct-Read KV SOTA ベンチマーク・アーキテクチャ比較レポート

本レポートは、Mugen v0.2（3 層ハイブリッド想起・残余 Micro-Anchor 合成・`<think>` ストリーミング・ヒステリシス）および **Mugen v0.3 直読みモード拡張（弾性フルウィンドウ借用・524k 遅延初期化・`llama.cpp` 量子化 KV 窓拡大・ゼロ再計算 SSD Direct-KV スナップショット・単一シーク合体 SSD I/O）** の合成データ上での実測結果と、**同一の物理 KV ウィンドウ予算 $W = 8,192$ スロット**を仮定した比較手法の簡易モデル・推定値、および適用境界をまとめた技術文書です。

## 1. 4 大競合 KV・長文脈陣営との構造比較マトリクス

| 比較軸 | 不可逆 KV 間引き (`SnapKV` / `TOVA` / `PyramidKV` 等) | CPU 動的ブロック選択 (`Quest` / `InfLLM` / `ShadowKV` 等) | 分散サービング KV 階層 (`vLLM` / `Mooncake` / `LMCache`) | 外部テキスト RAG (`Chunk BM25 + Vector DB`) | **Mugen v0.3 (`Elastic Direct + 3-Zone Virtual KV OS`)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **物理 VRAM スロット計算量** | 固定 $O(W)$ | 固定 $O(W)$（ただし全退避ブロックをホスト RAM 保持） | 要求長比例 $O(L)$（クラスタ DRAM / SSD プールへ分散） | 固定 $O(W)$ | **固定 $O(W)$（`active_slots <= W` 厳密保証・524k 遅延初期化対応）** |
| **短〜中距離（$\le W$）直読み実効窓** | 閾値超過直後から早期剪定 | 固定ローカル窓を超えると即ブロック退避 | 100% 直読み（上限超過で OOM） | 常にチャンク分割と再投入が発生 | **Zone 0/1 未使用枠を弾性借用し物理窓の `99.80%`（`8,176 / 8,192`）まで退避ゼロ直読み + Q4 KV 量子化で同一 VRAM 比 `3.55x` 拡大** |
| **退避ページの可逆性（クエリシフト耐性）** | 不可逆破棄（ターン 1 で捨てた証拠はターン 2 以降復元不能） | 可逆（ホスト DRAM 上限内のみ） | 可逆（Prefix ハッシュ一致が前提） | 可逆（生テキストチャンクを保持） | **完全可逆（Warm 量子化 KV + Cold トークン WAL を SSD 永続化・合体 SSD I/O で `17.55x` 高速読み出し）** |
| **意味想起（語彙重複ゼロ照合）** | 直近 Attention 重みのみ | 層ごとの Block Key 代表値内積 | 想起機能なし（Prefix 完全一致のみ） | 外部 Embedding モデル推論が必要 | **追加モデル不要の 128-bit Pre-RoPE Key `SimHash` + オンライン BM25/IDF + UTF-8 3-gram** |
| **予算超過時の広域集約** | 上位 $K$ トークンのみで残余脱落 | 上位 $B$ ブロックのみで残余脱落 | 全量ロードまたは OOM | チャンク上限で切り捨て | **高スコア Raw Page + 残余スロットへの `SynthSpan` Micro-Anchor 混成パッキング** |
| **`<think>` 推論中の動的想起とキャッシュ保護** | 生成中入れ替え不可 | ステップ毎のブロック入れ替えで RoPE / Prefix 振動が発生 | 静的プロンプト単位のみ | ターン開始時 1 回のみ | **`<think>` 区間限定ヒステリシス（微小ジッタ抑制・大変動のみ再パック・`</think>` 後完全凍結）** |
| **プロセス再起動後のコールド再開** | 不可（全履歴消失・最初から Re-Prefill） | 不可（揮発性 RAM 消失） | 永続バックエンド構成時のみ可 | テキストは残るが毎回チャンク全文を Re-Prefill | **ゼロ再計算 `direct_kv.mgkv` スナップショット（Transformer 再評価 `0` トークン）+ 不一致時 `.mgring` 自動フォールバック（256k 時 `240.94x` 短縮）** |
| **ハイブリッド SSM / 非単位シフト YaRN 対応** | Attention 専用（SSM 状態破壊） | Attention 専用 | ランタイム依存 | モデル非依存（毎回テキスト再投入） | **Mode A Direct Pre-RoPE KV DMA + Mode B `ContiguousShift` / `ContiguousReplay` 2 段階 LCP 差分再生** |
| **外部依存・ランタイム改修** | PyTorch / カスタム Attention カーネル改修 | カスタム CUDA カーネル改修 | 大規模 Python / C++ クラスタ基盤 | 外部 DB・Embedding サーバ | **外部クレート依存ゼロ (`std` のみ)・`#![forbid(unsafe_code)]` (`mugen-core`)・無改造 `llama.cpp` C11/C++17 接続** |

## 2. 統合ベンチマーク実測値

以下の数値はすべて `target/release/mugen bench --suite sota --tokens <N> --json` および `target/release/mugen bench --suite direct --tokens <N> --json` によるライブ実行の出力値です（物理ウィンドウ上限 $W = 8,192$ スロット）。

> **比較手法の数値について**: `mugen_v02` 以外の 5 手法は `crates/mugen-core/src/eval.rs` 内の簡易モデルであり、`SnapKV` / `Quest` / `InfLLM` / RAG 等の実装を動かした測定結果ではありません。
> - Axis 2 の値は、定数または圧縮比・スロット数だけから決まる推定値です。
> - Axis 1 とコールド再開生存率にも固定値が含まれます（例: `volatile_block_topk` のターン 4 は `0.5` 固定）。
> - `mugen_v02` の値も合成データによるもので、実モデルの回答精度ではありません。
> - 各手法の優劣を示す根拠としては使用できません。

### 2.1 論理 65,536 トークン（圧縮比 8x 相当、退避 952〜992 ページ）

| 手法 (`profiles[].name`) | ピーク物理スロット | Axis 1 `SCBench` 5 ターン想起率 | Axis 2 `RULER` 16x 想起率（`mugen_v02` 以外は推定値） | コールド再開生存率 | 累積 Re-Prefill トークン数 | `KVDiagnosis` (`high_ecov` / `miss` / `overflow` / `drift`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `full_kv`（非有界上界） | 65,536 | 100.00% | 100.00% | 100% | 0 | `5 / 0 / 0 / 0` |
| `sliding_sink`（固定滑り窓） | 8,192 | 0.00% | 3.12% | 0% | 0 | `0 / 5 / 0 / 0` |
| `irreversible_evict`（不可逆間引き） | 8,192 | 20.00% | 18.00% | 0% | 0 | `1 / 3 / 0 / 1` |
| `volatile_block_topk`（揮発 RAM ブロック選択） | 8,192 | 40.00% | 52.00% | 0% | 0 | `1 / 2 / 1 / 1` |
| `text_chunk_rag`（語彙チャンク RAG） | 8,192 | 30.00% | 50.00% | 100% | 2,112 | `1 / 2 / 1 / 1` |
| **`mugen_v02`** | **5,648** | **100.00%** | **100.00%** | **100%** | **128** | **`5 / 0 / 0 / 0`** |

- セレクタ検索レイテンシ（65,536 トークン時）: `p50 = 69 us`, `p99 = 123 us`
- コールド再開 Re-Prefill 短縮倍率（Axis 4）: `60.24x`（全量再投入 `65,536` トークン対 Mugen 再開 `1,088` トークン）

### 2.2 論理 262,144 トークン（圧縮比 32x 相当、退避 2,904〜3,952 ページ）

| 手法 (`profiles[].name`) | ピーク物理スロット | Axis 1 `SCBench` 5 ターン想起率 | Axis 2 `RULER` 16x 想起率（`mugen_v02` 以外は推定値） | コールド再開生存率 | 累積 Re-Prefill トークン数 | セレクタ検索 `p50` / `p99` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `full_kv`（非有界上界） | 262,144 | 100.00% | 100.00% | 100% | 0 | — |
| `sliding_sink` | 8,192 | 0.00% | 3.12% | 0% | 0 | — |
| `irreversible_evict` | 8,192 | 20.00% | 18.00% | 0% | 0 | — |
| `volatile_block_topk` | 8,192 | 40.00% | 52.00% | 0% | 0 | — |
| `text_chunk_rag` | 8,192 | 30.00% | 50.00% | 100% | 2,112 | — |
| **`mugen_v02`** | **5,648** | **100.00%** | **100.00%** | **100%** | **128** | **`298 us` / `359 us`** |

- コールド再開 Re-Prefill 短縮倍率（Axis 4, 262,144 トークン時）: **`240.94x`**（全量再投入 `262,144` トークン対 Mugen 再開 `1,088` トークン）
- 論理コンテキスト長を `65,536` から `262,144`（4 倍）へ拡大しても、`mugen_v02` のピーク物理スロット数は **`5,648`（上限 `8,192` 以下）のまま完全定数 $O(W)$** を維持し、検索 `p99` も 1 ミリ秒未満（`359 us`）に収まっています。

### 2.3 Axis 3 `<think>` ストリーミング・ヒステリシス・アブレーション実測値

| ストリーミング再パック方針 | 総 Zone 1 スワップ回数 | `</think>` 終了後のキャッシュ破壊フリップ回数 | 思考途中の新規証拠ページ捕捉 |
| :--- | ---: | ---: | :--- |
| `unconstrained_dynamic`（無制限ステップ毎更新） | 9 | 3 | 成功 (`true`) |
| `turn_start_frozen`（ターン開始時固定） | 0 | 0 | 失敗 (`false`) |
| **`mugen_think_hysteresis`（Mugen v0.2）** | **1** | **0** | **成功 (`true`)** |

### 2.4 v0.3 Direct-Read（直読みモード）拡張スイート実測値 (`mugen bench --suite direct`)

| v0.3 直読み拡張軸 | 従来 (v0.2 固定境界 / 非合体) | **Mugen v0.3 実測値** | 改善倍率・検証ゲート |
| :--- | :--- | :--- | :--- |
| **弾性 Direct-First ゼロ退避窓** (`#98`–`#100`) | `5,120 / 8,192` トークン（`W` 内で早期退避 `48` ページ発生） | **`8,176 / 8,192` トークン（`99.80%`、`W` 内退避 `0` ページ、上限 `8,192` 厳守）** | **`+59.69%` 直読み窓拡大** (`F-D01`–`F-D05`) |
| **524k (`w_ring = 524,288`) 遅延初期化** (`#101`–`#103`) | 起動時 `256 MiB` RoPE テーブル一括確保 + `1 GiB` Shadow 制限で拒否 | **起動 `< 1 us`（`0 us`）・初期 RoPE 確保 `0 B`・Mode B `524k+` 通過** | **`256 MiB -> 0 B` 即時起動** (`F-D06`–`F-D10`) |
| **1 GiB KV VRAM 予算あたり直読みスロット数** (`#104`–`#106`, 8B GQA) | `FP16 = 8,192` スロット | **`Q8_0 = 15,360` / `Q8(K)+Q4(V) = 20,160` / `Q4_0 = 29,120` スロット（4 GiB 時 `116,480`）** | **`3.55x` 物理直読み窓拡大** (`F-D11`–`F-D15`) |
| **ゼロ再計算 SSD Direct-KV コールド再開** (`#107`–`#109`) | `ring_tail.mgring` のトークン再 Prefill が必要 | **Zone 0 + Zone 2 計 `148` トークンを `prefill_evaluated_tokens = 0` で即時 KV 復元（破損時は自動 `.mgring` フォールバック）** | **再 Prefill `0` トークン** (`F-D16`–`F-D20`) |
| **単一シーク合体 SSD Warm KV 読み出し** (`#110`–`#112`, 16 ページ × 32 層) | `512` 回個別 `seek + read + CRC32C`（`16,055 us`） | **`1` 合体 I/O スパン読み出し + ページ単位 1 回 CRC32C（`915 us`）** | **`17.55x` 高速化（`512 -> 1` I/O）** (`F-D21`–`F-D25`) |


### 2.6 v0.4 Billion-Token 拡張定量結果（Phase 18〜22: `F-B01`〜`F-B25`）

`./target/release/mugen bench --suite billion --pages 1000000` および `--pages 16384 --json` による実測結果です。

| 検証項目 | 従来ベースライン (v0.3 / 線形走査) | v0.4 Billion-Token 実測値 | 達成ゲート |
| :--- | :--- | :--- | :--- |
| **1M 物理窓 `page_tokens` 自動調整 & 4Mi スナップショット** (`#124`–`#126`) | 固定 `64 tok/page` / 1Mi 上限 | **`512 tok/page`** / **`MID3` 16Mi ページ上限** / **`4,194,304 tok`** 上限 | `F-B01`–`F-B05` |
| **`u32` Count-Min Sketch DF (100k ページ)** (`#128`–`#130`) | `u16` (65,535 で飽和) | **`common_df = 100,000` 非飽和** / **`rare_idf = 11.107` vs `0.050`** | `F-B06`–`F-B10` |
| **2 段階階層セレクタ (1,000,000 ページ / ~5.12 億トークン)** (`#132`–`#134`) | 線形走査 `p50 = 54.954 ms` | **`p50 = 0.547 ms` / `p99 = 1.307 ms` (`100.55x` 高速化) / Recall@1 `100.0%`** | `F-B11`–`F-B15` |
| **記述子 SoA & 10 億トークン外挿** (`#136`–`#138`) | トークン全量 RAM 保持 (~2.5 GiB+) | 記述子 SoA のみ `84 B/page`（10 億トークンで `156.46 MiB`）。**セレクタ全体の常駐 RAM は実測約 `920 B/page` → 10 億トークン @ 512 tok/page で約 `1.7 GiB`**（※） | `F-B16`–`F-B20` |
| **`selector.mgidx` コールド再開 (512 ページ @ 512 tok/page)** (`#140`–`#142`) | WAL 全文再解析 `70.026 ms` | **一括チェックポイント読込 `0.401 ms` (`174.62x` 高速化)** + 末尾差分 WAL 再生 | `F-B21`–`F-B25` |

※ `84 B/page` には、同じく常駐する `WideBloom`（256 B/page）・ページ索引・アンカー転置が含まれません。約 `920 B/page` は、`on_disk_backed` のセレクタへ 262,144 ページ（512 tok/page、`CountMin256K`、合成テキスト）を `on_page_evicted_with_text` で登録した際の RSS 増分です（Linux x86_64）。約 `1.7 GiB` はその線形外挿で、コーパスにより変動します。

## 3. スコープと適用境界（Mugen の守備範囲と非対象領域）

1. **単一ノード / エッジ〜ワークステーション Virtual KV OS**:
   - Mugen は単一プロセス・単一ノード（コンシューマ GPU / Apple Silicon / 組み込みエッジ / ローカルワークステーション）において、固定物理ウィンドウ $W$ と NVMe SSD セッションを用いて実質無制限のマルチターン文脈とプロセス再起動耐性を提供するライブラリです。
   - データセンター規模のマルチノード Prefill/Decode 分離（RDMA / NVLink クラスタ全体の KV プール共有や動的バッチスケジューリング）は `vLLM` / `Mooncake` / `LMCache` の領域であり、Mugen の対象スコープ外です（ただし各ワーカーノード内のローカル SSD セッション層として併用可能です）。
2. **弾性 Direct-First 段階クロスオーバー（短〜中距離域でのオーバーヘッドゼロ運用）**:
   - 論理トークン長が物理ウィンドウ $W$ 以内に収まる領域では、Zone 2 が未使用の Zone 0 / Zone 1 スロットを弾性借用することで `kv_seq_rm` や中間トリミングを 1 回も発行せずネイティブ Direct KV と同一のゼロ退避パスで動作し、VRAM 予算 $W$ を超えた瞬間から 3 ゾーン SSD ページングへシームレスに移行します。

## 4. 再現手順

```bash
# 1. 全 Rust / C11 / C++17 / F-W39 SOTA + F-D24/F-D25 Direct-Read 回帰ゲートの実行
bash scripts/verify_ci_gates.sh

# 2. 64k / 256k 論理トークンでの 4 軸 6 ベースライン SOTA ベンチマークおよび v0.3 Direct-Read スイート実行
./target/release/mugen bench --suite sota --tokens 65536
./target/release/mugen bench --suite sota --tokens 262144 --json
./target/release/mugen bench --suite direct --tokens 262144 --json
./target/release/mugen bench --suite billion --pages 1000000

# 3. Markdown 比較表の出力と F-W31..F-W36 スキーマ検証
python3 examples/sota_bench_runner.py --mugen-bin ./target/release/mugen --tokens 262144

# 4. YaRN 524k 4 バリアント反事実プローブ（--resume 対応）および 3 ファミリ GGUF スイート
python3 examples/yarn_direct_context_probe.py --dry-run
python3 examples/run_3family_gguf_suite.py --dry-run
```
