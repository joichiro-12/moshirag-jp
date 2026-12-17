"""back-end の起動の判定器。

ユーザ発話の途中までのテキストから、back-end（検索・推論）の起動が要るかを判定する小さい分類器と、
その確率から起動・取り消し・確定を決める発火の規則。使い方は README.md。
"""

from moshirag_judge.policy import Event, TriggerPolicy

__all__ = ["Event", "TriggerPolicy"]
