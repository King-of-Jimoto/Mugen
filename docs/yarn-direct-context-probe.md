# YaRN 直接コンテキスト拡張プローブ（復元記録および Phase 10-1 再開・計測拡張）

## 経緯

2026-12-21、Devin セッション「MugenのKVキャッシュ・コンテキスト溢れテスト」
（13:26〜17:57 JST）において、Mugen の退避（3-Zone ページング）とは独立した対照軸として、
「退避を行わず、モデル自身が単一ウィンドウ内で直接読める物理上限を YaRN でどこまで伸ばせるか」の検証が実施されました。
当時のセッションはオンデマンド枠上限（`out_of_quota`）により 524,288 トークン試験の途中で終了したため、
`examples/yarn_direct_context_probe.py` は記録された実験条件と反事実4変種（正解列 `50 / 200 / 50 / 370`）を再構成し、
さらに途中終了から1試行単位で安全に再開できるチェックポイント機構（Phase 10-1: Issue `#78`）を備えています。

## 実験条件と反事実4変種

- 想定モデル例: Qwen3.5 4B（Q4_K_M）、公称上限 262,144 トークン
- KV キャッシュ量子化: `q8_0` 固定（全試行共通）
- 位置スケーリング対照: 標準（`--rope-scaling none`） vs YaRN（`--rope-scaling yarn --yarn-factor 2`）
- モデル重み・ロジット処理・サンプラは無改変（`--temp 0`）
- 反事実4変種（無料枠・通常枠・A社契約を文書の冒頭・中央・末尾に分散配置）:
  1. `base`: 無料50・通常200・A社無料 → 正解 `50`
  2. `a_switched_to_standard`: 無料50・通常200・A社を通常へ変更 → 正解 `200`（追従すべき変更）
  3. `standard_limit_changed_irrelevant`: 無料50・通常370・A社無料 → 正解 `50`（無関係な変更への耐性）
  4. `free_limit_changed_relevant`: 無料370・通常200・A社無料 → 正解 `370`（追従すべき変更）

## 記録済み実測値（T4 / 15,360 MiB VRAM）

| 入力トークン | 標準 (`none`) | YaRN 2倍 (`yarn`) | 備考 |
|---:|---|---|---|
| 512 | 4/4 | 4/4 | 契約変更への追従・無関係変更への耐性を確認 |
| 32,768 | 4/4 | 4/4 | 両条件とも 4/4 |
| 278,528 | 未実施 | 4/4 | 公称上限超。Prefill 651 秒 |
| 524,288 | 2/2（対照2変種） | 4/4 | 2026-12-23 Kaggle T4×2 で完走。詳細は下記 |

## 524,288 トークン完走結果（2026-12-23、Kaggle T4×2）

条件: Qwen3.5 4B Q4_K_M、KV `q8_0`、`--temp 0`、生成上限 1024、
`llama-tokenize` による正確カウントで入力 524,255 トークン
（`prompt_eval_tokens` 524,263）。YaRN 4変種と標準位置対照2変種
（`base` / `standard_limit_changed_irrelevant`）の計6件を、
T4 2台に変種並列で割り当てて実行した。各件約 2,190 秒、
prefill 約 240 tok/s。512 トークン sanity は YaRN で 4/4。

| 条件 | 変種 | 正解 | 回答 | 所要秒 |
|---|---|---:|---:|---:|
| YaRN 2倍 | `base` | 50 | 50 | 2,187.78 |
| YaRN 2倍 | `a_switched_to_standard` | 200 | 200 | 2,178.31 |
| YaRN 2倍 | `standard_limit_changed_irrelevant` | 50 | 50 | 2,193.33 |
| YaRN 2倍 | `free_limit_changed_relevant` | 370 | 370 | 2,185.37 |
| 標準位置 | `base` | 50 | 50 | 2,192.47 |
| 標準位置 | `standard_limit_changed_irrelevant` | 50 | 50 | 2,186.76 |

判定: YaRN 4/4 は確定したが、標準位置対照も 2/2 で通ったため、
この測定では「YaRN が効いた」とは言えない。素の Qwen3.5 4B が
公称上限 262,144 の2倍の長さでも本対照課題を通る余力がある、
というのが結論である。差を出すには長さではなく課題側
（多段追跡・集計など）を難しくする必要がある。

注意点:

- 生成は GBNF grammar `root ::= [0-9]{1,4}` で数字のみに制約した。
  Qwen3.5 は生の completion 形式でも `<think>` を開き、
  生成上限64では答えに届かず sanity 0/4、
  `--reasoning off --reasoning-budget 0` もチャットテンプレートを
  通らない形式では効かず再び 0/4 だったためである。
  grammar は答えの形式のみを制約し、想起する数値自体は自由だが、
  278,528 トークン時の無制約測定とは条件が異なる。
- 各変種1試行のみ。フィラーは反復文で、事実は冒頭・中央・末尾の
  3点配置であり、課題としては易しい部類である。

## Phase 10-1 拡張機能（`--resume`・改ざん防止・クロスオーバー境界特定）

1. **1試行単位のアトミック保存と `--resume` 再開**:
   - 各 `(checkpoint_tokens, variant)` の完了直後に同一ディレクトリ内の一時ファイル（`NamedTemporaryFile` + `os.fsync` + `os.replace`）で `{ "meta": ..., "results": [...], "summary": {...} }` をアトミック更新します。
   - 524,288 トークン試験がタイムアウトやクォータ上限で中断しても、`--out results.json --resume` を付けて再実行するだけで完了済み変種をスキップして再開できます。
2. **実験条件不一致ガード（`F-W24`）**:
   - `--resume` 時に既存 JSON の `meta`（`model_basename`, `rope_scaling`, `yarn_factor`, `yarn_orig_ctx`, `kv_cache_type`）を照合し、1項目でも異なる場合は混在汚染を防ぐため非ゼロ終了コードで即座に拒否します。
3. **リソース・スループット計測と Direct → Mugen 3-Zone クロスオーバー推奨**:
   - `llama-cli` の標準エラー出力から `prefill_tok_per_sec`・`eval_tok_per_sec`・GPU バッファ合計 `reported_vram_mib` を抽出し、子プロセスピーク RSS（`peak_child_rss_mib`）と併せて記録します。
   - `summary.verified_direct_read_ceiling_tokens` に 4/4 正解を達成した最大チェックポイントを記録し、VRAM 予算内で直接読める上限までは Direct-First（退避ゼロ）、それを超える超長文履歴では Mugen 3-Zone SSD ページングへシームレスに移行するクロスオーバー境界を定量化します。

## 再現コマンド

```bash
# 1. dry-run 自己テスト（モデル・GPU 不要: F-W24 条件不一致拒否・アトミック再開・テレメトリ解析を検証）
python3 examples/yarn_direct_context_probe.py --dry-run

# 2. YaRN 2倍での実測および中断時の再開（--resume）
python3 examples/yarn_direct_context_probe.py \
    --llama-cli /path/to/llama-cli \
    --model /path/to/Qwen3.5-4B-Q4_K_M.gguf \
    --checkpoints 512,32768,278528,524288 \
    --rope-scaling yarn --yarn-factor 2 --yarn-orig-ctx 262144 \
    --out results-yarn.json --resume

# 3. 対照実験（標準 RoPE 位置設定）
python3 examples/yarn_direct_context_probe.py \
    --llama-cli /path/to/llama-cli \
    --model /path/to/Qwen3.5-4B-Q4_K_M.gguf \
    --checkpoints 278528,524288 \
    --rope-scaling none \
    --out results-native.json --resume
```

正確なトークン数でパディングする場合は `--tokenizer-bin /path/to/llama-tokenize` を指定します（省略時は近似文字数換算となり、`meta.token_count_approximate: true` が記録されます）。
