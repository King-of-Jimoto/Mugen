# Mugen 技術仕様書 (Draft v0.1)

**プロジェクト名**: `Mugen` (`libmugen` — Virtual KV & Out-of-Core Context Paging Engine)  
**ステータス**: Architecture Draft v0.1  
**作成日**: 2026-12-20  
**対象環境**: ローカルLLM推論ランタイム (`llama.cpp` / GGML / カスタムRust・C/C++推論エンジン)

## 1. 背景とエンジン分離の設計根拠

LLMの物理コンテキスト枠（VRAM上のKVキャッシュ容量 $W$）を固定したまま、論理コンテキスト長 $L$ をローカルストレージ（SSD）上限まで拡張するためには、**「テンソル空間のKVライフサイクル管理」**と**「トークン・意味空間の検索インデックス」**を明確に分離する必要がある。

Babelea（決定論的トークン知識層）等の外部知識レイヤーから **Mugen** を独立エンジンとして分離する理由は以下の3点に集約される。

1. **責務とデータ型の分離**: トークン知識層はモデル非依存（重みゼロ・テンソル形状非依存）であるのに対し、KVページングはモデルの層数・KVヘッド数・次元数・量子化形式（`FP16` / `Q8_0` / `Q4_0`）・RoPE周波数基底に密結合する。両者を分離することで双方の単一責任と移植性を維持できる。
2. **単独動作の保証**: Mugenは最小構成の組み込みセレクタ（トークンMinHash＋Attention累積スコア履歴）を内蔵し、外部RAGなしでも単体の「無限コンテキストKVスワップエンジン」として任意のローカルLLMランタイム上で完結動作する。
3. **プラガブル拡張（外部知識エンジンの疎結合接続）**: C-ABIのセレクタ抽象境界（`mugen_selector_vtable_t`）を公開することで、Babelea等を外部プラグインとして接続した際には「Pre-RoPE KVの直接DMAマウント」と「状態上書き済み圧縮トークンの再水和」をハイブリッドに使い分けられる。

## 2. 設計目標と非目標

### 2.1 設計目標 (Goals)

- **定数VRAM消費 $O(W)$**: 論理履歴長 $L$ が $10^7 \sim 10^9$ トークンに達しても、VRAM上のKVキャッシュ消費量を物理ウィンドウ $W$（例: $8,192$ トークン）以下に厳密固定する。
- **RoPE劣化の完全回避**: モデルが参照する全物理スロットの位置インデックスを常に学習済みスイートスポット $[0, W)$ 内に維持する。
- **ミリ秒級のPre-RoPE KV復帰**: 退避時にRoPE適用前の $(K_{\text{pre}}, V)$ を量子化ブロックとしてSSDに保存し、復帰時は対象ブロックのみを読み出して現在スロット位置へオンザフライ再回転（Re-RoPE）することで、過去のMLPおよびQKV射影の再計算をゼロにする。
- **情報欠落ゼロ (100% Eviction)**: スライディング窓から押し出される全トークンおよび対応KVブロックを破棄せず永続化する。

### 2.2 非目標 (Non-Goals)

- ベースモデル重みのファインチューニングやアーキテクチャ改変。
- 1回のForwardパスにおける全論理トークン $L$ への同時Dense Attention（スパース選択された上位ページ＋直近窓のみが単一ステップのAttention対象となる）。
- 分散クラスタ間のネットワーク越しKV転送（v0.1はローカルNVMe SSD `mmap` / `pread` に特化する）。

## 3. 3ゾーン仮想KVアドレス空間

物理VRAM上のKVキャッシュスロット $[0, W)$ を、役割の異なる3つの連続ゾーンに分割して管理する。

| ゾーン | 物理スロット範囲 | 標準サイズ例 ($W = 8,192$) | 役割と退避ポリシー |
| :--- | :--- | ---: | :--- |
| **Zone 0: Pinned Anchor** | $[0, W_{\text{pin}})$ | $1,024\text{ tok}$ | 先頭Attention Sink（$4 \sim 16\text{ tok}$）＋システム指示＋常駐前提枠。VRAM常駐・退避禁止。 |
| **Zone 1: Swap-In Window** | $[W_{\text{pin}}, W_{\text{pin}} + W_{\text{swap}})$ | $2,048\text{ tok}$ | 過去ページ（固定長ブロック $B = 64\text{ tok}$ 単位）および合成トークンの動的マウント枠。LRUまたはターン境界で置換。 |
| **Zone 2: Sliding Ring** | $[W_{\text{pin}} + W_{\text{swap}}, W)$ | $5,120\text{ tok}$ | 直近の入出力ストリーム枠。上限到達時、最古の $M$ ブロック（例: $8 \times 64 = 512\text{ tok}$）をSSDへ退避し、残存スロットを左シフトする。 |

### 3.1 Pre-RoPE保存とRe-RoPE再配置の数理仕様

Transformerの各層 $l \in [0, N_{\text{layer}})$ において、QKV射影直後・RoPE回転適用直前のKeyテンソルを $K_{\text{pre}}^{(l)}$、Valueテンソルを $V^{(l)}$ とする。

1. **退避時キャプチャ**: Zone 2で生成された各トークンの $(K_{\text{pre}}^{(l)}, V^{(l)})$ は、生成時点の局所的な先行文脈を織り込んだ表現となっている。退避時は回転済みの $K^{(l)}$ ではなく **$K_{\text{pre}}^{(l)}$** を量子化して `.mgpage` に書き出す。これにより、逆回転（$\text{RoPE}^{-1}$）の繰り返しによるFP16/BF16丸め誤差の蓄積を完全に防ぐ。
2. **Zone 1へのマウント**: 論理ページ $P_k$（長さ $B$ トークン）をZone 1の物理開始位置 $p_0$ にマウントする際、ページ内のオフセット $i \in [0, B)$ に対して以下の直交回転を適用してVRAMへ書き込む。

$$K_{\text{VRAM}}^{(l)}[p_0 + i] = \text{RoPE}\left(\text{Dequant}(\hat{K}_{\text{pre}}^{(l)}[P_k, i]),\ p_0 + i\right)$$

$$V_{\text{VRAM}}^{(l)}[p_0 + i] = \text{Dequant}(\hat{V}^{(l)}[P_k, i])$$

この操作により、同一ページ内の2トークン $(i, j)$ 間の相対RoPE距離は $(p_0 + j) - (p_0 + i) = j - i$ となり生成時と厳密に一致する一方、Zone 2の現在トークン $p_{\text{curr}} < W$ からの相対距離も学習済み範囲内に収まる。

3. **複数ページマウント時の順序規約**: 複数の論理ページ $\{P_{k_1}, P_{k_2}, \dots\}$ をZone 1へ同時にマウントする場合は、必ず**元の論理時刻の昇順（$k_1 < k_2 < \dots$）**に物理スロットを割り当てることで、時系列の因果順序を維持する。

## 4. 帯域・容量モデルと量子化仕様

生のFP16 KVをそのままSSDに書き出すと容量・帯域ともに過剰となるため、ページ退避時にグループサイズ32のブロック量子化を標準適用する。

代表的な8BクラスGQAモデル（32層、KVヘッド数 8、ヘッド次元 128、1トークンあたり要素数 $32 \times 2 \times 8 \times 128 = 65,536$）におけるページサイズ（$B = 64\text{ tok/page}$）とI/O遅延の理論値は以下の通りである。

| 保存形式 | 1トークン容量 | 1ページ容量 ($64\text{ tok}$) | $512\text{ tok}$ (8ページ) 復帰転送量 | Gen4 NVMe ($5\text{ GiB/s}$) 読込時間 | $1,000$万トークン保持時のSSD消費量 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **FP16 (無圧縮)** | $128.0\text{ KiB}$ | $8.00\text{ MiB}$ | $64.0\text{ MiB}$ | $12.5\text{ ms}$ | $1.22\text{ TiB}$ |
| **Q8_0 (8.5 bit/elem)** | $68.0\text{ KiB}$ | $4.25\text{ MiB}$ | $34.0\text{ MiB}$ | $6.6\text{ ms}$ | $648.5\text{ GiB}$ |
| **Q4_0 (4.5 bit/elem)** | $36.0\text{ KiB}$ | $2.25\text{ MiB}$ | $18.0\text{ MiB}$ | $3.5\text{ ms}$ | $343.3\text{ GiB}$ |
| **Token-Only (`.mgtok`のみ)** | $\approx 4\text{ B}$ | $256\text{ B}$ | $2.0\text{ KiB}$ | $< 0.05\text{ ms}$ (+GPU Prefill) | $38.1\text{ MiB}$ |

### 4.1 ティアリング（階層退避）ポリシー

SSD容量を節約しつつ高速復帰を維持するため、Mugenは2段階のストレージ階層を持つ。

- **Warm KV Tier (`.mgpage`)**: 直近数万〜数十万トークン分のPre-RoPE量子化KVページを保持（リング上限または容量上限を設定可能）。ヒット時は `Mode A (Direct KV Mount)` により計算ゼロ・数ミリ秒でVRAMへ復帰する。
- **Cold Token Tier (`.mgtok` / 外部セレクタ領域)**: Warm KVの上限を超えた超長期履歴はPre-RoPE KVテンソルのみを解放し、トークン列とメタデータのみを永久保持する。ヒット時は `Mode B (Token Re-hydration)` によりZone 1へ512〜1,024トークンだけ再Prefillして復帰する。これにより、SSD容量が限られた環境でも論理コンテキスト長無限を破綻なく維持できる。

## 5. オンディスクフォーマット仕様

セッションディレクトリ配下に以下の3ファイルを配置する。すべてリトルエンディアン、64バイトアラインとする。

### 5.1 モデル互換ヘッダ (`MugenModelSignature`, 64 bytes)

誤ったモデルや異なるRoPE設定のKVページをマウントして推論が静かに壊れる事故を防ぐため、`.mgidx` と `.mgpage` の先頭64バイトで以下を厳密照合する。1ビットでも不一致の場合は `Direct KV Mount` を拒否し、自動的に `Token Re-hydration` へフォールバックする。

- `magic`: `"MUGENKV\x01"` (8 bytes)
- `model_weights_hash`: モデル重みメタデータのSHA-256先頭128-bit (16 bytes)
- `vocab_hash`: トークナイザ語彙ハッシュ (8 bytes)
- `n_layer` (`u16`), `n_head_kv` (`u16`), `head_dim` (`u16`), `page_tokens` (`u16`)
- `quant_type` (`u8`: `0=FP16`, `1=BF16`, `2=Q8_0`, `3=Q4_0`), `flags` (`u8`), `reserved` (`u16`)
- `rope_freq_base` (`f32`), `rope_freq_scale` (`f32`)
- `header_crc32c` (`u32`), `padding` (`12 bytes`)

### 5.2 ファイル構成

1. **`manifest.mgidx`**: 論理ページID (`u64`) から `.mgpage` 内のバイトオフセット、`.mgtok` 内のトークンオフセット、ティア状態（`RESIDENT` / `WARM_KV` / `COLD_TOK`）、作成タイムスタンプ、64-bit MinHashスケッチ、ブロックCRC32Cへの固定長インデックステーブル。
2. **`pages.mgpage`**: 4 KiB境界アラインされた固定サイズPre-RoPE KVブロック配列。`pread` / `io_uring` / `mmap(MADV_RANDOM)` による並列ゼロコピー読み出しに対応する。
3. **`tokens.mgtok`**: 退避された全論理トークンID列（`u32`）およびUTF-8原文スパンの追記専用ログ（CRC32C付きWAL互換）。

## 6. プラガブル `Selector` とランタイムC-ABI仕様

MugenコアはRust（`#![forbid(unsafe_code)]` コア＋薄いFFI境界）またはC11互換ライブラリ（`libmugen`）としてビルドし、以下の2つのC-ABI境界を公開する。

### 6.1 外部セレクタプラグイン境界 (`mugen_selector_vtable_t`)

外部の知識・検索エンジンは、以下のコールバックテーブルを登録するだけでページ選択ロジックを置き換えられる（未登録時は内蔵のMinHash＋Attentionスコアセレクタが動作する）。

```c
typedef enum {
    MUGEN_CANDIDATE_RAW_PAGE   = 1, /* Mode A: page_id の Pre-RoPE KV を直接マウント */
    MUGEN_CANDIDATE_SYNTH_SPAN = 2, /* Mode B: 矛盾解決・圧縮済みトークン列を再水和 */
} mugen_candidate_kind_t;

typedef struct {
    mugen_candidate_kind_t kind;
    uint64_t               page_id;      /* MUGEN_CANDIDATE_RAW_PAGE 時に使用 */
    const uint32_t        *synth_tokens; /* MUGEN_CANDIDATE_SYNTH_SPAN 時に使用 */
    uint32_t               n_tokens;
    float                  score;
} mugen_mount_candidate_t;

typedef struct {
    void *user_ctx;

    /* Zone 2 からブロックが退避される瞬間に発火 */
    int (*on_page_evicted)(
        void           *user_ctx,
        uint64_t        page_id,
        uint64_t        logical_pos_start,
        const uint32_t *token_ids,
        uint32_t        n_tokens,
        const char     *utf8_text,
        size_t          utf8_len,
        int64_t         unix_ts
    );

    /* ターン開始時または <think> ストリーム中の識別子検知時に発火 */
    int (*select_mounts)(
        void                    *user_ctx,
        const uint32_t          *query_tokens,
        uint32_t                 n_query_tokens,
        uint32_t                 swap_budget_tokens,
        mugen_mount_candidate_t *out_candidates,
        uint32_t                 max_candidates,
        uint32_t                *out_count
    );
} mugen_selector_vtable_t;
```

### 6.2 推論エンジン（`llama.cpp` 等）側の統合フック（3点のみ）

推論ランタイム側の改修を最小限に抑えるため、フック箇所は以下の3関数に限定する。

1. **`mugen_tap_pre_rope(engine, layer_idx, logical_pos, k_pre_ptr, v_ptr)`**
   Forwardパス内のQKV射影直後・RoPEカーネル直前で呼び出し、未退避バッファに `K_pre, V` をステージングする。
2. **`mugen_step_ring(engine, n_new_tokens)`**
   デコードまたはPrefillステップごとにZone 2の残容量を検査し、閾値超過時に最古の $M$ ページを量子化して `.mgpage` / `.mgtok` へ非同期フラッシュしつつ、`on_page_evicted` を通知し、Zone 2残存スロットのRoPE位置シフトを実行する。
3. **`mugen_prepare_turn_or_stream(engine, latest_tokens, n_tokens)`**
   ユーザ入力確定時、および推論ストリーム中（`<think>` ブロック内の句点・改行・新規シンボル出現時）に `select_mounts` を呼び出し、現在のZone 1に未マウントの候補ページがあれば `Mode A (Re-RoPE DMA)` または `Mode B (Mini-Prefill)` でZone 1を差分更新する。

## 7. 全文集計タスク（Global Aggregation）への階層ロールアップ拡張

単一ステップでVRAMに乗るのは $W$ トークン以下であるため、「過去全履歴の網羅的要約・統計」を補完するオプション機能として **Rollup Hook** を定義する。

- 連続する $R$ ページ（例: $R = 16$ ページ $= 1,024\text{ tok}$）がZone 2から退避されるごとに、バックグラウンドまたはアイドル時に軽量サマリ（抽出キーワード・エンティティ一覧・中間要約スパン）を生成して上位階層のメタページ（Level-1 Rollup Page）として登録可能とする。
- これにより、局所的な事実・コード参照は `Level-0` の生Pre-RoPE KVページで厳密に回答し、大域的な振り返りクエリは `Level-1+` のロールアップページ群をZone 1にマウントすることで対応する。

## 8. v0.1 実装に向けた未決事項（Decision Checklist）

実装フェーズに入る前に以下の3パラメータを決定する。

1. **ターゲット推論バックエンドの第一優先**: `llama.cpp` (GGMLバックエンドフック) をリファレンス実装の初手とするか、Rust製の独自軽量ランタイム（Candle / Burn / 純Rust推論コア）を初手とするか。
2. **Zone 2 シフト時の再回転方式**: Zone 2内の物理位置シフト時に「VRAMとは別にホストRAM上のリングバッファに直近 $W_{\text{ring}}$ 分の `K_pre` を保持して正確に再回転する（丸め誤差ゼロ・RAM数十〜数百MB消費）」か、「VRAM上の回転済み $K$ に直接 $\text{RoPE}(-\Delta p)$ を掛ける（ホストRAM消費ゼロ・数回のシフトで微小なFP16誤差あり）」か。
3. **標準ページ粒度 $B$**: 細粒度なスワップインに有利な `64 tok/page` とするか、ファイルシステム4KiB境界・SSDスループット効率に優れる `128 tok/page` とするか。
