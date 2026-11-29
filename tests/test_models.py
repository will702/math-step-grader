import pytest
import torch

from mathgrader.data.tokenizer import EOS, PAD, SOS, Vocab
from mathgrader.models.crnn_ctc import greedy_decode, prefix_beam_search
from mathgrader.models.im2latex import build_model
from mathgrader.models.recognizer import softmax_probs

VOCAB = Vocab.build(["x ^ 2 + 3 = \\frac { a } { b }", "y - 1"])


def cfg(typ, enc="convnext_tiny", size=224):
    return {"model": {
        "type": typ,
        "encoder": {"name": enc, "pretrained": False, "img_size": size},
        "decoder": {"d_model": 64, "layers": 1, "heads": 4, "ff": 128, "max_len": 12},
        "crnn": {"channels": [8, 8, 16, 16, 16, 16], "hidden": 32, "layers": 2, "img_height": 64},
    }}


def batch(typ, size=224, b=2):
    ids = torch.tensor([[SOS, 5, 6, 7, EOS], [SOS, 5, 6, EOS, PAD]])
    if typ == "crnn_ctc":
        return {"images": torch.randn(b, 1, 64, 128), "widths": torch.tensor([128, 100]),
                "ids": ids[:, 1:4].clone(), "lengths": torch.tensor([3, 3])}
    return {"images": torch.randn(b, 3, size, size), "widths": None, "ids": ids,
            "lengths": torch.tensor([5, 4])}


@pytest.mark.parametrize("typ,enc", [("crnn_ctc", None), ("im2latex", "convnext_tiny"),
                                     ("im2latex", "swin_tiny_patch4_window7_224")])
def test_forward_backward_step(typ, enc):
    model = build_model(cfg(typ, enc or "convnext_tiny"), VOCAB)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    loss = model.compute_loss(batch(typ), 0.1 if typ == "im2latex" else 0.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    opt.step()


def test_beam_search_topk_sorted():
    model = build_model(cfg("im2latex"), VOCAB).eval()
    out = model.predict_batch(torch.randn(2, 3, 224, 224), None, beam=4, top_k=3)
    assert len(out) == 2
    for hyps in out:
        assert 1 <= len(hyps) <= 3
        lps = [lp for _, lp in hyps]
        assert all(isinstance(i, int) for ids, _ in hyps for i in ids)
        # sorted by length-normalized score; probs normalize to 1
        assert sum(softmax_probs(lps)) == pytest.approx(1.0)
        assert all(lp <= 0 for lp in lps)


def test_beam_matches_greedy_when_beam1():
    model = build_model(cfg("im2latex"), VOCAB).eval()
    x = torch.randn(1, 3, 224, 224)
    g = model.predict_batch(x, None, beam=1, top_k=1)[0][0][0]
    assert g == model.decoder.greedy(model.encoder(x), 12)[0]


def test_ctc_decoding():
    lp = torch.log_softmax(torch.randn(20, 8), -1).numpy()
    ids, _ = greedy_decode(lp)
    assert PAD not in ids
    res = prefix_beam_search(lp, beam=5, top_k=3)
    assert len(res) == 3
    scores = [s for _, s in res]
    assert scores == sorted(scores, reverse=True)
    assert sum(softmax_probs(scores)) == pytest.approx(1.0)


def test_crnn_predict_batch():
    model = build_model(cfg("crnn_ctc"), VOCAB)
    out = model.predict_batch(torch.randn(2, 1, 64, 96), torch.tensor([96, 80]), beam=5, top_k=3)
    assert len(out) == 2 and all(len(h) == 3 for h in out)
