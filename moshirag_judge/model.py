"""判定器のモデル：小型の言語モデルの 2 値の分類器（要・不要）。

ModernBERT-ja（sbintuitions/modernbert-ja-130m など）と、デコーダ型の小型モデル（llm-jp/llm-jp-3-440m など）で動く。
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "sbintuitions/modernbert-ja-130m"
MAX_LEN = 128


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class Judge:
    """トークナイザと分類器をまとめ、テキストから「要」の確率を出す。"""

    def __init__(self, model, tokenizer, device: str = "cpu", max_len: int = MAX_LEN):
        self.model, self.tok, self.device, self.max_len = model.to(device), tokenizer, device, max_len

    @classmethod
    def load(cls, name_or_path: str | Path = DEFAULT_MODEL, device: str = "auto", max_len: int = MAX_LEN) -> "Judge":
        """事前学習の重み（学習の起点）か、学習した判定器（save で保存したもの）を読む。"""
        name = str(name_or_path)
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token or tok.unk_token
        kwargs = {"num_labels": 2, "torch_dtype": torch.float32}
        if AutoConfig.from_pretrained(name).model_type == "modernbert":
            # transformers 4.48 の sdpa は、パディングの多いバッチで出力が NaN になる。eager を使う
            kwargs["attn_implementation"] = "eager"
        model = AutoModelForSequenceClassification.from_pretrained(name, **kwargs)
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tok.pad_token_id
        return cls(model, tok, pick_device(device), max_len)

    def encode(self, texts: list[str]) -> dict:
        self.tok.truncation_side = "left"  # 長い入力は、新しい側（発話の終わり）を残す
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        enc.pop("token_type_ids", None)  # デコーダ型の分類器は受け取らない
        return {k: v.to(self.device) for k, v in enc.items()}

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch_size: int = 256) -> list[float]:
        """各テキストの「要」の確率。"""
        self.model.eval()
        out: list[float] = []
        for i in range(0, len(texts), batch_size):
            logits = self.model(**self.encode(texts[i : i + batch_size])).logits.float()
            out += torch.softmax(logits, -1)[:, 1].tolist()
        return out

    def save(self, path: str | Path) -> None:
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
