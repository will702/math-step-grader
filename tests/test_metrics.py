import pytest

from mathgrader.evaluate import bleu, cer, confusions, exprate, similar_symbol_report


def test_cer_known():
    assert cer(["x + 1"], ["x + 1"]) == 0
    assert cer(["x + 2"], ["x + 1"]) == pytest.approx(1 / 3)
    # corpus level: 1 error over 3 + 3 reference tokens
    assert cer(["x + 2", "a - b"], ["x + 1", "a - b"]) == pytest.approx(1 / 6)
    assert cer([""], ["a b"]) == 1.0
    assert cer(["ab"], ["ac"], level="char") == 0.5


def test_exprate():
    preds = ["x + 1", "x + 2", "y + 9 9", "z"]
    refs = ["x + 1", "x + 1", "y + 1", "q w e"]
    assert exprate(preds, refs) == 0.25
    assert exprate(preds, refs, 1) == 0.5
    assert exprate(preds, refs, 2) == 0.75


def test_bleu():
    assert bleu(["a b c d e"], ["a b c d e"]) == pytest.approx(100.0)
    assert 0 < bleu(["a b c d f"], ["a b c d e"]) < 100


def test_confusions():
    c = confusions([r"\alpha + a", "l + 1", "x"], [r"a + a", "1 + 1", "x y"])
    assert c[("a", r"\alpha")] == 1
    assert c[("1", "l")] == 1
    assert sum(c.values()) == 2  # deletion of y is not a substitution
    rep = similar_symbol_report(c)
    assert rep[r"\alpha <-> a"] == 1 and rep["1 <-> l"] == 1
