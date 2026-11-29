import numpy as np
import torch

from mathgrader.data.tokenizer import Vocab
from mathgrader.models.im2latex import build_model
from mathgrader.models.recognizer import Recognizer

VOCAB = Vocab.build(["x ^ 2 + 3 = \\frac { a } { b }"])


def make_ckpt(path, typ):
    cfg = {"model": {
        "type": typ,
        "encoder": {"name": "convnext_tiny", "pretrained": True, "img_size": 96},
        "decoder": {"d_model": 64, "layers": 1, "heads": 4, "ff": 128, "max_len": 10},
        "crnn": {"channels": [8, 8, 16, 16, 16, 16], "hidden": 32, "layers": 1,
                 "max_width": 128},
    }, "preprocess": {"adaptive_threshold": False, "deskew": False}, "augment": {}}
    cfg["model"]["encoder"]["pretrained"] = False
    model = build_model(cfg, VOCAB)
    torch.save({"model": model.state_dict(), "config": cfg, "vocab": VOCAB.tokens}, path)


def check(rec, top_k):
    imgs = [np.full((40, 120), 255, np.uint8), np.random.randint(0, 255, (30, 200), np.uint8)]
    out = rec.predict(imgs, top_k=top_k)
    assert len(out) == 2
    for hyps in out:
        assert 1 <= len(hyps) <= top_k
        assert all(isinstance(s, str) and isinstance(p, float) for s, p in hyps)
        probs = [p for _, p in hyps]
        assert abs(sum(probs) - 1) < 1e-6


def test_im2latex_recognizer(tmp_path):
    make_ckpt(tmp_path / "m.pt", "im2latex")
    check(Recognizer.from_checkpoint(str(tmp_path / "m.pt"), device="cpu"), 3)


def test_crnn_recognizer(tmp_path):
    make_ckpt(tmp_path / "c.pt", "crnn_ctc")
    rec = Recognizer.from_checkpoint(str(tmp_path / "c.pt"), device="cpu")
    check(rec, 3)
    assert rec.num_params > 0


def test_predict_detokenizes_and_orders_probs(tmp_path):
    make_ckpt(tmp_path / "m.pt", "im2latex")
    rec = Recognizer.from_checkpoint(str(tmp_path / "m.pt"), device="cpu")
    ids = [rec.vocab.stoi[t] for t in ["x", "=", "a"]]
    # beam 2 has the higher raw log-prob but the lower length-normalised score
    hyps = [(ids, -2.0), (ids[:1], -1.9)]
    rec.model.predict_batch = lambda *a, **k: [hyps]
    out = rec.predict([np.full((40, 120), 255, np.uint8)], top_k=2)[0]
    assert [t for t, _ in out] == ["x = a", "x"]  # beam order preserved
    assert out[0][1] > out[1][1] and abs(sum(p for _, p in out) - 1) < 1e-6

    digits = [rec.vocab.stoi.get(t) for t in ["x", "="]]
    rec.vocab = type(rec.vocab)([*rec.vocab.tokens, "1", "2", ".", "5"])
    toks = [rec.vocab.stoi[t] for t in ["1", "2", ".", "5"]]
    rec.model.predict_batch = lambda *a, **k: [[(digits + toks, -1.0)]]
    out = rec.predict([np.full((40, 120), 255, np.uint8)], top_k=1)[0]
    assert out[0][0] == "x = 12.5"


def test_predict_is_thread_safe(tmp_path):
    import threading

    make_ckpt(tmp_path / "m.pt", "im2latex")
    rec = Recognizer.from_checkpoint(str(tmp_path / "m.pt"), device="cpu")
    active, peak = 0, 0
    orig = rec._predict

    def spy(*a, **k):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            return orig(*a, **k)
        finally:
            active -= 1

    rec._predict = spy
    img = [np.full((40, 120), 255, np.uint8)]
    ts = [threading.Thread(target=rec.predict, args=(img,)) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert peak == 1
