"""moshirag_judge のテスト。重みの取得が要らないように、判定器は小さい乱数の ModernBERT か、偽の判定器を使う。"""

import json

import pytest

from moshirag_judge.evaluate import auroc, metrics
from moshirag_judge.labels import cut, export, fold, read_rows, split, with_prefixes
from moshirag_judge.policy import Event, TriggerPolicy
from moshirag_judge.stream import StreamingJudge


def _conversation():
    return {
        "turns": [
            {"user": "ねえ、ちょっといいかな。", "need": False, "need_raw": "不要", "lead": "", "body": "はい、どうぞ。"},
            {"user": "日本で二番目に大きな湖はどこ？", "need": True, "need_kind": "事実", "lead": "えーと、二番目に大きな湖ですね。", "body": "霞ヶ浦です。"},
            {"user": "", "need": True},
            {"user": "判定の無いターン"},
        ]
    }


def test_export_and_read(tmp_path):
    d = tmp_path / "s02"
    d.mkdir()
    (d / "scenario_000001.json").write_text(json.dumps(_conversation(), ensure_ascii=False), encoding="utf-8")
    (d / "broken.json").write_text("{", encoding="utf-8")
    out = tmp_path / "labels.jsonl"
    n = export([d], out)
    assert n == {"conversations": 1, "rows": 2, "need": 1, "unreadable": 1}
    rows = read_rows(out)
    assert [r["need"] for r in rows] == [False, True]
    assert rows[1]["kind"] == "事実"
    assert rows[1]["ctx"] == ["人: ねえ、ちょっといいかな。", "モシ: はい、どうぞ。"]


def test_split_keeps_conversation_together():
    rows = [{"conv": f"c{i}", "k": k, "user": "あ", "need": True} for i in range(200) for k in range(3)]
    train, dev, test = split(rows)
    assert len(train) + len(dev) + len(test) == len(rows)
    for part, folds in ((train, set(range(8))), (dev, {8}), (test, {9})):
        assert {fold(r["conv"]) for r in part} <= folds


def test_cut_and_prefixes():
    assert cut("あいうえおかきくけこ", 0.5) == "あいうえお"
    assert cut("あ", 0.25) == "あ"
    rows = [{"user": "日本で二番目に大きな湖はどこ？", "need": True}, {"user": "こんにちは", "need": False}]
    texts, labels = with_prefixes(rows, n_prefix=2)
    assert len(texts) == 6 and labels == [1, 1, 1, 0, 0, 0]
    assert texts[0] == rows[0]["user"] and all(rows[0]["user"].startswith(t) for t in texts[:3])
    assert with_prefixes(rows, n_prefix=0)[0] == [r["user"] for r in rows]


def test_auroc_and_metrics():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    m = metrics([1, 1, 0, 0], [0.95, 0.6, 0.7, 0.1])
    assert m["th0.5"]["agreement"] == 0.75
    assert m["th0.9"] == {"precision": 1.0, "recall": 0.5}


def test_policy_launch_cancel_commit():
    p = TriggerPolicy(launch=0.5, commit=0.9, cancel=0.2, patience=2)
    assert p.update(0.3) == []
    assert p.update(0.6) == [Event.LAUNCH]
    assert p.update(0.1) == []
    assert p.update(0.1) == [Event.CANCEL]
    assert p.update(0.95) == [Event.LAUNCH]
    assert p.end_of_utterance() == Event.COMMIT
    assert p.launched is False and p.score == 0.0
    assert p.update(0.6) == [Event.LAUNCH]
    assert p.end_of_utterance() == Event.PASS


def test_policy_smoothing_and_validation():
    p = TriggerPolicy(launch=0.5, commit=0.9, smooth=2)
    assert p.update(0.8) == [Event.LAUNCH]
    p.reset()
    assert p.update(0.2) == []
    assert p.update(0.7) == []  # 平均 0.45
    assert p.update(0.7) == [Event.LAUNCH]  # 平均 0.7
    with pytest.raises(ValueError):
        TriggerPolicy(launch=0.9, commit=0.5)


class _FakeJudge:
    """「？」か「教えて」を含めば 0.95、「どこ」「何」を含めば 0.6、ほかは 0.05 を返す。"""

    device = "cpu"

    def predict_proba(self, texts, batch_size=256):
        def p(t):
            if "？" in t or "教えて" in t:
                return 0.95
            return 0.6 if ("どこ" in t or "何" in t) else 0.05

        return [p(t) for t in texts]


def test_streaming_judge_events():
    sj = StreamingJudge(_FakeJudge(), TriggerPolicy())
    steps = [sj.push(ch) for ch in "湖はどこ？"]
    assert [s.text for s in steps][-1] == "湖はどこ？"
    assert [e for s in steps for e in s.events] == [Event.LAUNCH]
    assert steps[2].events == [] and steps[3].events == [Event.LAUNCH]
    assert sj.end_of_utterance() == Event.COMMIT
    assert sj.text == ""
    for ch in "こんにちは":
        assert sj.push(ch).events == []
    assert sj.end_of_utterance() == Event.PASS
    assert sj.replace("何を教えて").prob == 0.95


def test_tiny_model_trains_and_predicts(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "ModernBertConfig"):
        pytest.skip("transformers が ModernBERT に対応していない")
    from tokenizers import Tokenizer, models, pre_tokenizers

    from moshirag_judge.model import Judge
    from moshirag_judge.train import train

    chars = sorted(set("湖はどこ？こんにちは教えて今日天気いいね"))
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, **{c: i + 4 for i, c in enumerate(chars)}}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]")
    cfg = transformers.ModernBertConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                        pad_token_id=0, cls_token_id=2, sep_token_id=3, bos_token_id=2, eos_token_id=3, num_labels=2,
                                        global_attn_every_n_layers=1, local_attention=8)
    torch.manual_seed(0)
    model = transformers.ModernBertForSequenceClassification._from_config(cfg, attn_implementation="eager")
    judge = Judge(model, tok, "cpu", max_len=16)
    texts = ["湖はどこ？", "教えて", "こんにちは", "今日はいい天気", "湖", "どこ？"] * 20
    labels = [1, 1, 0, 0, 0, 1] * 20
    info = train(judge, texts, labels, epochs=6, batch_size=8, lr=3e-3, log_every=1000)
    assert info["steps"] == 90
    probs = judge.predict_proba(["湖はどこ？", "こんにちは"])
    assert all(0.0 <= p <= 1.0 for p in probs) and probs[0] > probs[1]
    judge.save(tmp_path / "model")
    again = Judge.load(tmp_path / "model", "cpu", max_len=16)
    assert again.predict_proba(["湖はどこ？"])[0] == pytest.approx(probs[0], abs=1e-5)
