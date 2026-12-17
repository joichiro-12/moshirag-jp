# moshirag_judge/

back-end の起動の判定器。ユーザ発話の途中までのテキストから、back-end（検索・推論）を起動するかを判定する。

日本語 MoshiRAG では、front-end が `<ret>` を出力して back-end を起動する。この判定を front-end の外に出し、
音声認識のテキストが届くたびに小さい分類器で判定して、harness が `<ret>` を挿入する構成のための部品。

## 構成

```
labels.py    s02 の会話から、ユーザ発話ごとの検索の要否（教師のラベル）を取り出す
model.py     判定器（小型の言語モデルの 2 値の分類器）
train.py     学習。途中までの入力にも全文のラベルを付けて学習する
evaluate.py  評価。発話の途中の時点ごとに、教師の判定との一致を出す
policy.py    発火の規則。確率から、起動・取り消し・確定を決める
stream.py    ストリーミングの判定。テキストが届くたびに判定し、事象を出す
```

## 考え方

- 教師：`moshirag_data` の s02 は、ユーザ発話ごとに LLM が検索の要否を判定している（`turns[*].need`）。この判定を正解とし、小さい分類器に蒸留する
- 途中までの入力：日本語は、質問かどうかが文末で決まることが多い。全文だけで学習した分類器は、発話の途中の入力を不要と判定する。各発話に、途中までの入力（文字数の 25・50・75・90% から 2 つ）を全文のラベルで足して学習する
- 発火の規則：back-end の起動は取り消せるので、低い閾値（launch）で早く起動する。`<ret>` の挿入は front-end の応答を変えるので、ユーザ発話の終わりに高い閾値（commit）で確定する

## 使い方

依存は torch と transformers（ModernBERT を使うので 4.48 以上）。

```bash
# 1. 教師のラベルを作る（s02 の出力のディレクトリを渡す。複数可）
python -m moshirag_judge.labels --s02 <s02 のディレクトリ> --out need_labels.jsonl

# 2. 学習する（評価の発話での指標は <out>/result.json）
python -m moshirag_judge.train --labels need_labels.jsonl --out runs/judge

# 3. 評価する
python -m moshirag_judge.evaluate --model runs/judge/model --labels need_labels.jsonl

# 4. 動かす（発話を 1 文字ずつ入力したときの確率と事象を表示する）
python -m moshirag_judge.stream --model runs/judge/model --text "日本で二番目に大きな湖はどこですか"
```

学習の起点は `--model` で選ぶ。既定は `sbintuitions/modernbert-ja-130m`。CPU で試すなら、
`--model sbintuitions/modernbert-ja-30m --limit 12000 --device cpu` で数分で通る。

データは会話名で学習・開発・評価に 8：1：1 で分ける（同じ会話の発話は同じ側に入る）。

## harness から使う

```python
from moshirag_judge.model import Judge
from moshirag_judge.policy import Event, TriggerPolicy
from moshirag_judge.stream import StreamingJudge

sj = StreamingJudge(Judge.load("runs/judge/model"), TriggerPolicy(launch=0.5, commit=0.9))
for piece in asr_stream:                 # 音声認識のトークンが届くたび
    step = sj.push(piece)
    if Event.LAUNCH in step.events:      # back-end を起動する（取り消せる）
        ...
    if Event.CANCEL in step.events:      # 起動を取り消す
        ...
if sj.end_of_utterance() is Event.COMMIT:  # ユーザ発話の終わり
    ...                                  # <ret> を挿入する
```

音声認識が途中結果を書き換えたときは、`sj.replace(text)` でテキストを差し替える。

## まだ無いもの

- 判定は届くたびに全文を入れ直す。前の計算の再利用はしていない
- 直前のターン（文脈）は入力に使っていない。ラベルの JSONL には `ctx` として残してある
- ユーザ発話の終わりは、呼ぶ側が決めて `end_of_utterance()` を呼ぶ。終話の検出は入っていない
- 既定の閾値は仮の値。launch は、発話の最初の数文字でも超えることがある
