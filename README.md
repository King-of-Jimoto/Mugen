# Mugen (無限)

**Standalone Out-of-Core Virtual KV & Context Paging Engine for Local LLM Runtimes**

Mugen は、ローカル LLM 推論ランタイム（`llama.cpp` / GGML / カスタム Rust・C/C++ 推論エンジン）において、**VRAM 上の物理 KV キャッシュ枠 $W$ を一定サイズに固定したまま、論理コンテキスト長 $L$ をローカルストレージ（NVMe SSD）の上限まで拡張する**独立型仮想 KV ページングエンジンです。

特定の RAG・知識エンジン（Babelea 等）からは完全に分離された単体エンジンとして設計されており、外部依存ゼロで単独動作しつつ、C-ABI のセレクタ境界（`mugen_selector_vtable_t`）を介して外部検索・知識レイヤーを疎結合プラグインとして接続できます。

## Core Concepts

1. **3-Zone Virtual KV Address Space**: 物理 KV スロット $[0, W)$ を `Zone 0: Pinned Anchor`（Attention Sink＋常駐枠）、`Zone 1: Swap-In Window`（動的ページイン枠）、`Zone 2: Sliding Ring`（直近ストリーム枠）に分割し、VRAM 消費を $O(W)$ に厳密固定します。
2. **Pre-RoPE KV Eviction & On-the-Fly Re-RoPE**: 退避時に RoPE 回転適用直前の $(K_{\text{pre}}, V)$ をブロック量子化（`Q8_0` / `Q4_0`）して SSD へ保存し、復帰時は対象ページのみを読み出して現在の物理スロット位置へ再回転（Re-RoPE）することで、過去の MLP・QKV 射影の再計算ゼロかつ RoPE 外挿劣化ゼロを実現します。
3. **Warm KV / Cold Token 2-Tier Storage**: 直近履歴は `Mode A (Direct Pre-RoPE KV Mount)` で数ミリ秒で DMA 復帰し、Warm 容量上限を超えた超長期履歴は `Mode B (Token Re-hydration)` へ自動降格することで、限られた SSD 容量でも論理コンテキスト上限を維持します。
4. **Pluggable Selector ABI**: デフォルトの内蔵セレクタ（MinHash＋Attention 累積スコア）に加え、`mugen_selector_vtable_t` 経由で外部インデックス（Babelea 等）から生 KV ページ指定と状態解決済みトークン注入をハイブリッドに駆動できます。

## Documentation

- [Architecture & Technical Specification (Draft v0.1)](docs/SPEC.md)
