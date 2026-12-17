"""教師のラベル：s02 の会話から、ユーザ発話ごとの検索の要否を取り出す。

s02（text_dialogue/s02_dialogue.py・s02s_single_turn.py）は、ユーザ発話ごとに LLM が検索の要否を判定し、
`turns[*].need` に残している。これを判定器の教師にする。

    python -m moshirag_judge.labels --s02 <s02 のディレクトリ> [<s02 のディレクトリ> ...] --out need_labels.jsonl

1 行：{"conv": 会話名, "k": ターンの番号, "ctx": 直前の発話（最大 4 つ）, "user": ユーザ発話, "need": bool, "kind": 要の種類}
"""

from __future__ import annotations

import argparse
import json
import random
import zlib
from pathlib import Path
from typing import Iterable, Iterator

PREFIX_FRACTIONS = (0.25, 0.5, 0.75, 0.9)


def rows_of_conversation(conv: str, data: dict) -> Iterator[dict]:
    """s02 の 1 会話から、ユーザ発話ごとの行を作る。need の無いターンは飛ばす。"""
    hist: list[str] = []
    for k, turn in enumerate(data.get("turns", [])):
        user = str(turn.get("user", "")).strip()
        if not user or "need" not in turn:
            continue
        yield {
            "conv": conv,
            "k": k,
            "ctx": hist[-4:],
            "user": user,
            "need": bool(turn["need"]),
            "kind": turn.get("need_kind") or turn.get("need_raw", ""),
        }
        hist.append("人: " + user)
        reply = " ".join(x for x in (turn.get("lead", ""), turn.get("body", "")) if x).strip()
        if reply:
            hist.append("モシ: " + reply)


def export(s02_dirs: Iterable[str | Path], out: str | Path) -> dict:
    """s02 のディレクトリの *.json を読み、JSONL に書く。件数を返す。"""
    n = {"conversations": 0, "rows": 0, "need": 0, "unreadable": 0}
    with open(out, "w", encoding="utf-8") as fo:
        for d in s02_dirs:
            for p in sorted(Path(d).glob("*.json")):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    n["unreadable"] += 1
                    continue
                n["conversations"] += 1
                for row in rows_of_conversation(p.stem, data):
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n["rows"] += 1
                    n["need"] += row["need"]
    return n


def read_rows(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fold(conv: str) -> int:
    """会話名から 0〜9 の番号を決める。同じ会話の発話は、同じ側に入る。"""
    return zlib.crc32(conv.encode()) % 10


def split(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """学習（0〜7）・開発（8）・評価（9）に分ける。"""
    train = [r for r in rows if fold(r["conv"]) <= 7]
    dev = [r for r in rows if fold(r["conv"]) == 8]
    test = [r for r in rows if fold(r["conv"]) == 9]
    return train, dev, test


def cut(text: str, fraction: float) -> str:
    """発話の先頭から、文字数の割合 fraction までを返す（1 文字は残す）。"""
    return text[: max(1, int(round(len(text) * fraction)))]


def with_prefixes(rows: list[dict], n_prefix: int = 2, seed: int = 20261215) -> tuple[list[str], list[int]]:
    """学習の入力を作る。各発話に、全文と、途中までの入力 n_prefix 個を、全文のラベルで足す。

    発話の途中では、質問の文末がまだ入力されていない。全文だけで学習した判定器は、途中の入力を不要と判定する。
    途中までの入力にも全文のラベルを付けると、発話の途中から最終の判定を予測するようになる。
    """
    rng = random.Random(seed)
    texts, labels = [], []
    for r in rows:
        fractions = [1.0] + rng.sample(PREFIX_FRACTIONS, k=min(n_prefix, len(PREFIX_FRACTIONS)))
        for f in fractions:
            texts.append(cut(r["user"], f))
            labels.append(int(r["need"]))
    return texts, labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s02", nargs="+", required=True, help="s02 の出力のディレクトリ（複数可）")
    ap.add_argument("--out", required=True, help="出力の JSONL")
    a = ap.parse_args()
    print(json.dumps(export(a.s02, a.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
