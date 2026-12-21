# YaRN 直接コンテキスト拡張プローブ（復元記録）

## 経緯

2026-12-21、Devin セッション「MugenのKVキャッシュ・コンテキスト溢れテスト」
（13:26〜17:57 JST）が、Mugen の退避（ページング）とは別方向として、
「退避を使わず、モデル自身が長い入力を直接読める範囲を広げる」検証を行った。
セッションはオンデマンド使用量の消滅（`out_of_quota`）で 524,288 トークン
試験の途中に終了し、検証スクリプトはコミットも添付もされず失われた。

`examples/yarn_direct_context_probe.py` は、記録された条件と正解列から
その検証を再構成したものである。原本そのものではない。

## 条件

- モデル: Qwen3.5 4B（Q4_K_M）、公称上限 262,144 トークン
- GPU: T4（VRAM 15,360 MiB、ドライバ 580.196.07）
- KV キャッシュ: Q8_0 に固定（全試行共通）
- 位置設定: 標準 vs YaRN 2倍
- 重み・ロジット処理・サンプラには手を入れていない
- 問題: 事実を1つだけ変えた対照4変種。正解列 `50 / 200 / 50 / 370`
  - 無料50・通常200・A社無料 → 50
  - A社を通常に変更 → 200（変わるべき場合）
  - 通常枠だけ370に変更・A社無料 → 50（変わってはいけない場合）
  - 無料枠を370に変更・A社無料 → 370（変わるべき場合）
- 根拠（無料枠・通常枠・A社の契約）は文書の冒頭・中央・末尾に配置

## 実測結果（記録値）

| 入力トークン | 標準 | YaRN 2倍 | 備考 |
|---:|---|---|---|
| 512 | 4/4 | 4/4 | 契約変更に追従、無関係な変更では維持 |
| 32,768 | 4/4 | 4/4 | |
| 278,528 | 未実施 | 4/4 | 公称上限超。読み込み 651 秒 |
| 524,288 | 未完 | 未完 | 枠確保のみ成功（T4 使用量 14,375 MiB）。読み込み見込み約35分、途中でセッション終了 |

278,528 トークン採点直後、検証コードの採点関数で正常終了時の戻り値が
未定義になって停止する不具合があった。修正後の再実行でも 278,528 で
4/4 を再確認し、停止地点を越えて読み込み再開できたことが記録されている。
復元スクリプトの `score_answer` はこの経路を明示的にガードし、
dry-run の自己テストで検証する。

## 未完項目

- 524,288 トークンでの YaRN 版完走と、標準位置設定との対照
- 上記が終わるまで「YaRN が効いた」とは言えない。278,528 の 4/4 は
  YaRN 条件での結果であり、標準条件でも通る可能性は未排除

## 再現

```bash
# dry-run（モデル不要、採点関数の自己テストとプロンプト生成）
python3 examples/yarn_direct_context_probe.py --dry-run

# 実測（llama.cpp と GGUF が必要）
python3 examples/yarn_direct_context_probe.py \
    --llama-cli /path/to/llama-cli \
    --model /path/to/Qwen3.5-4B-Q4_K_M.gguf \
    --checkpoints 512,32768,278528,524288 \
    --rope-scaling yarn --yarn-factor 2 \
    --out results-yarn.json

# 対照（標準位置設定）
python3 examples/yarn_direct_context_probe.py \
    --llama-cli /path/to/llama-cli \
    --model /path/to/Qwen3.5-4B-Q4_K_M.gguf \
    --checkpoints 278528,524288 \
    --rope-scaling none \
    --out results-native.json
```

トークン数の正確なパディングには `--tokenizer-bin`（llama-tokenize）を
渡す。渡さない場合は近似カウントになり、結果 JSON に
`token_count_approximate: true` と記録される。
