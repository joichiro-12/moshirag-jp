"""判定器の学習：教師のラベル（s02 の need）を、小型の言語モデルの分類器に蒸留する。

    python -m moshirag_judge.train --labels need_labels.jsonl --out runs/judge [--model sbintuitions/modernbert-ja-130m]

出力：<out>/model（学習した判定器）、<out>/result.json（評価の発話での指標）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from moshirag_judge.evaluate import evaluate
from moshirag_judge.labels import read_rows, split, with_prefixes
from moshirag_judge.model import DEFAULT_MODEL, Judge


def length_batches(texts: list[str], batch_size: int, steps: int, rng: random.Random) -> list[list[int]]:
    """長さの近い入力でバッチを作る（パディングを減らす）。100 バッチ分ずつ長さで並べて切り、順を混ぜる。"""
    batches: list[list[int]] = []
    while len(batches) < steps:
        order = list(range(len(texts)))
        rng.shuffle(order)
        for c in range(0, len(order), batch_size * 100):
            chunk = sorted(order[c : c + batch_size * 100], key=lambda i: len(texts[i]))
            part = [chunk[k : k + batch_size] for k in range(0, len(chunk), batch_size)]
            rng.shuffle(part)
            batches += part
    return batches[:steps]


def train(judge: Judge, texts: list[str], labels: list[int], epochs: float = 1.0, batch_size: int = 64, lr: float = 3e-5,
          seed: int = 0, log_every: int = 200) -> dict:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = judge.model
    steps = int(math.ceil(len(texts) / batch_size * epochs))
    warmup = max(1, steps // 20)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 1 - s / steps))
    model.train()
    t0 = time.time()
    for s, idx in enumerate(length_batches(texts, batch_size, steps, rng)):
        enc = judge.encode([texts[i] for i in idx])
        y = torch.tensor([labels[i] for i in idx], device=judge.device)
        loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"損失が有限でない（step {s + 1}）")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if s % log_every == 0 or s == steps - 1:
            print(f"[train] step {s + 1}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    return {"steps": steps, "train_rows": len(texts), "train_sec": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="moshirag_judge.labels で作った JSONL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="学習の起点（Hugging Face の名前か、手元の置き場）")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--n_prefix", type=int, default=2, help="各発話に足す、途中までの入力の数（0 なら全文だけ）")
    ap.add_argument("--limit", type=int, default=0, help="試し：学習に使う発話の数")
    ap.add_argument("--eval_limit", type=int, default=0, help="試し：評価に使う発話の数")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="CPU のスレッド数（0 なら既定）")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)

    train_rows, _, test_rows = split(read_rows(a.labels))
    if a.limit:
        random.Random(a.seed).shuffle(train_rows)
        train_rows = train_rows[: a.limit]
    if a.eval_limit:
        test_rows = test_rows[: a.eval_limit]
    texts, labels = with_prefixes(train_rows, a.n_prefix)
    judge = Judge.load(a.model, a.device)
    print(f"[train] {a.model} device={judge.device} train_rows={len(texts)} test={len(test_rows)}", flush=True)
    res = {"model": a.model, "epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr, "n_prefix": a.n_prefix}
    res.update(train(judge, texts, labels, a.epochs, a.batch_size, a.lr, a.seed))
    judge.save(os.path.join(a.out, "model"))
    res["test"] = evaluate(judge, test_rows)
    with open(os.path.join(a.out, "result.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(res["test"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
