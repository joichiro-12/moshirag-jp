"""発火の規則：判定器の確率から、back-end の起動・取り消しと、<ret> の挿入の確定を決める。

back-end の起動は取り消せるので、低い閾値で早く行う。<ret> の挿入は front-end の応答を変えるので、
ユーザ発話が終わった時点に、高い閾値で確定する。

    policy = TriggerPolicy()
    for p in probabilities:              # トークンが届くたび
        for event in policy.update(p):
            ...                          # Event.LAUNCH で back-end を起動、Event.CANCEL で取り消す
    event = policy.end_of_utterance()    # Event.COMMIT なら <ret> を挿入、Event.PASS なら何もしない
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class Event(str, Enum):
    LAUNCH = "launch"  # back-end を起動する（取り消せる）
    CANCEL = "cancel"  # 起動した back-end を取り消す
    COMMIT = "commit"  # <ret> を挿入する（確定）
    PASS = "pass"  # 呼び出さない（確定）


@dataclass
class TriggerPolicy:
    """2 段の閾値の発火の規則。

    launch: 平滑化した確率がこの値以上で back-end を起動する
    commit: ユーザ発話の終わりに、平滑化した確率がこの値以上なら <ret> を挿入する
    cancel: 起動の後、平滑化した確率がこの値を patience 回続けて下回ったら取り消す
    smooth: 平滑化に使う直近の確率の個数（1 なら平滑化しない）
    """

    launch: float = 0.5
    commit: float = 0.9
    cancel: float = 0.2
    patience: int = 3
    smooth: int = 1
    launched: bool = field(default=False, init=False)
    _recent: deque = field(default_factory=deque, init=False, repr=False)
    _below: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.cancel <= self.launch <= self.commit <= 1.0:
            raise ValueError("cancel <= launch <= commit にする")
        if self.smooth < 1 or self.patience < 1:
            raise ValueError("smooth と patience は 1 以上にする")

    @property
    def score(self) -> float:
        """平滑化した確率（まだ入力が無ければ 0）。"""
        return sum(self._recent) / len(self._recent) if self._recent else 0.0

    def update(self, p: float) -> list[Event]:
        """新しい確率を 1 つ入れ、起きた事象を返す。"""
        self._recent.append(float(p))
        while len(self._recent) > self.smooth:
            self._recent.popleft()
        s = self.score
        if not self.launched:
            if s >= self.launch:
                self.launched, self._below = True, 0
                return [Event.LAUNCH]
            return []
        self._below = self._below + 1 if s < self.cancel else 0
        if self._below >= self.patience:
            self.launched, self._below = False, 0
            return [Event.CANCEL]
        return []

    def end_of_utterance(self) -> Event:
        """ユーザ発話の終わりで確定する。次の発話のために状態を戻す。"""
        event = Event.COMMIT if self.score >= self.commit else Event.PASS
        self.reset()
        return event

    def reset(self) -> None:
        self.launched, self._below = False, 0
        self._recent.clear()
