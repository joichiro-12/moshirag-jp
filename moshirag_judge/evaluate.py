"""判定器の評価：発話の途中までの入力で、教師の判定とどこまで一致するか。

    python -m moshirag_judge.evaluate --model <学習した判定器> --labels need_labels.jsonl [--out result.json]

発話の文字数の 25・50・75・90・100% の時点ごとに、教師との一致、AUROC、閾値ごとの適合率と要の再現率を出す。
"""

from __future__ import annotations

import argparse
import json
import time

from moshirag_judge.labels import cut, read_rows, split

FRACTIONS = (0.25, 0.5, 0.75, 0.9, 1.0)
THRESHOLDS = (0.5, 0.8, 0.9, 0.95)


def auroc(labels: list[int], scores: list[float]) -> float:
    """順位和による AUROC（同じ値は平均の順位）。"""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    n1 = sum(labels)
    n0 = len(labels) - n1
    if not n1 or not n0:
        return float("nan")
    return (sum(r for r, y in zip(ranks, labels) if y) - n1 * (n1 + 1) / 2) / (n1 * n0)


def metrics(labels: list[int], probs: list[float]) -> dict:
    n1 = sum(labels)
    out = {"auroc": round(auroc(labels, probs), 4)}
    for th in THRESHOLDS:
        pred = [p >= th for p in probs]
        hit = sum(1 for p, y in zip(pred, labels) if p and y)
        fired = sum(pred)
        d = {"precision": round(hit / fired, 4) if fired else None, "recall": round(hit / n1, 4) if n1 else None}
        if th == 0.5:
            d["agreement"] = round(sum(1 for p, y in zip(pred, labels) if p == bool(y)) / len(labels), 4)
        out[f"th{th}"] = d
    return out


def evaluate(judge, rows: list[dict]) -> dict:
    """途中までの入力の時点ごとの指標と、1 回の判定の時間。"""
    labels = [int(r["need"]) for r in rows]
    res = {"n": len(rows), "need_rate": round(sum(labels) / len(labels), 4)}
    for f in FRACTIONS:
        res[f"{int(f * 100)}%"] = metrics(labels, judge.predict_proba([cut(r["user"], f) for r in rows]))
    times = []
    for r in rows[:120]:
        t0 = time.perf_counter()
        judge.predict_proba([r["user"]])
        times.append(time.perf_counter() - t0)
    times = sorted(times[20:]) or sorted(times)
    res["latency_ms"] = {"device": judge.device, "median": round(1000 * times[len(times) // 2], 2), "p90": round(1000 * times[int(len(times) * 0.9)], 2)}
    return res


def main() -> None:
    from moshirag_judge.model import Judge

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--part", default="test", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _, dev, test = split(read_rows(a.labels))
    rows = dev if a.part == "dev" else test
    if a.limit:
        rows = rows[: a.limit]
    res = evaluate(Judge.load(a.model, a.device), rows)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
