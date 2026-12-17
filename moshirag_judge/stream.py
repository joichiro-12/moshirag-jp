"""ストリーミングの判定：音声認識のテキストが届くたびに判定し、発火の規則で事象を出す。

    python -m moshirag_judge.stream --model runs/judge/model --text "日本で二番目に大きな湖はどこですか"

--text を省くと、標準入力の 1 行を 1 発話として読む。発話を 1 文字ずつ入力したときの確率と事象を表示する。
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

from moshirag_judge.policy import Event, TriggerPolicy


@dataclass
class Step:
    text: str  # ここまでに届いたテキスト
    prob: float  # 判定器の「要」の確率
    score: float  # 平滑化した確率
    events: list[Event]
    ms: float  # この判定にかかった時間


class StreamingJudge:
    """届いたテキストをためて、届くたびに判定する。1 発話ごとに end_of_utterance() を呼ぶ。"""

    def __init__(self, judge, policy: TriggerPolicy | None = None):
        self.judge, self.policy, self.text = judge, policy or TriggerPolicy(), ""

    def push(self, piece: str) -> Step:
        """音声認識の新しいトークン（テキストの続き）を入れる。"""
        self.text += piece
        t0 = time.perf_counter()
        prob = self.judge.predict_proba([self.text])[0]
        ms = 1000 * (time.perf_counter() - t0)
        events = self.policy.update(prob)
        return Step(self.text, prob, self.policy.score, events, ms)

    def replace(self, text: str) -> Step:
        """音声認識が途中結果を書き換えたとき、ここまでのテキストを差し替えて判定し直す。"""
        self.text = ""
        return self.push(text)

    def end_of_utterance(self) -> Event:
        """ユーザ発話の終わり。<ret> を挿入するか（COMMIT）、しないか（PASS）を返す。"""
        self.text = ""
        return self.policy.end_of_utterance()


def run_utterance(sj: StreamingJudge, utterance: str, show=print) -> Event:
    """発話を 1 文字ずつ入力し、経過を表示する。"""
    for ch in utterance:
        step = sj.push(ch)
        mark = " ".join(f"<{e.value}>" for e in step.events)
        show(f"  {step.prob:5.3f} {step.ms:5.1f} ms  {step.text} {mark}".rstrip())
    final = sj.end_of_utterance()
    show(f"  発話の終わり → <{final.value}>")
    return final


def main() -> None:
    from moshirag_judge.model import Judge

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="学習した判定器")
    ap.add_argument("--text", action="append", help="判定する発話（複数可）。省くと標準入力を読む")
    ap.add_argument("--launch", type=float, default=0.5)
    ap.add_argument("--commit", type=float, default=0.9)
    ap.add_argument("--cancel", type=float, default=0.2)
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    judge = Judge.load(a.model, a.device)
    policy = TriggerPolicy(launch=a.launch, commit=a.commit, cancel=a.cancel, smooth=a.smooth)
    sj = StreamingJudge(judge, policy)
    for line in a.text or sys.stdin:
        line = line.strip()
        if line:
            print(line)
            run_utterance(sj, line)


if __name__ == "__main__":
    main()
