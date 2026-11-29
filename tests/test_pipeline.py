import json

import numpy as np

from mathgrader.data.render import render_page
from mathgrader.pipeline import GradingPipeline

LINE_KEYS = {"index", "bbox", "latex", "confidence", "candidates", "used_alternative", "status",
             "message", "correction"}  # fmt: skip
TOP_KEYS = {"image_size", "first_error_line", "num_lines", "lines"}


def _check_contract(out):
    assert set(out) == TOP_KEYS
    json.dumps(out)
    for ln in out["lines"]:
        assert set(ln) == LINE_KEYS
        assert ln["status"] in {"given", "ok", "error", "ok_after_error", "unparseable"}
        for c in ln["candidates"]:
            assert set(c) == {"latex", "prob"}


def test_grade_latex_contract():
    out = GradingPipeline().grade_latex(["2x+3=7", "2x=10", "x=5"])
    _check_contract(out)
    assert out["image_size"] is None and out["num_lines"] == 3
    assert out["first_error_line"] == 1
    assert [ln["status"] for ln in out["lines"]] == ["given", "error", "ok_after_error"]
    assert out["lines"][1]["correction"] == "2 x = 4"
    assert out["lines"][0]["bbox"] is None and out["lines"][0]["confidence"] is None


def test_grade_image_without_recognizer():
    img, _ = render_page(["2x+3=7", "2x=4", "x=2"], np.random.default_rng(0))
    out = GradingPipeline().grade_image(img)
    _check_contract(out)
    assert out["num_lines"] == 3 and out["image_size"] == [img.shape[1], img.shape[0]]
    assert all(ln["latex"] == "" and ln["status"] == "unparseable" for ln in out["lines"])
    assert out["lines"][0]["message"] == "Model OCR belum dimuat — edit LaTeX manual"


class FakeRecognizer:
    """Returns the GT LaTeX in call order (one candidate list per crop)."""

    def __init__(self, latex):
        self.latex = latex
        self.calls = 0

    def predict(self, images, top_k=3):
        assert all(im.ndim == 2 and im.dtype == np.uint8 for im in images)
        out = [[(self.latex[i], 0.9), ("x", 0.05)] for i in range(len(images))]
        self.calls += 1
        return out


def test_grade_image_with_fake_recognizer():
    latex = [r"2x+3=7", r"2x=7+3", r"2x=10", r"x=5"]
    img, _ = render_page(latex, np.random.default_rng(4))
    pipe = GradingPipeline(FakeRecognizer(latex), {"preprocess": {"deskew": True}})
    out = pipe.grade_image(img)
    _check_contract(out)
    assert [ln["latex"] for ln in out["lines"]] == latex
    assert out["first_error_line"] == 1
    assert out["lines"][1]["bbox"] is not None and out["lines"][1]["confidence"] == 0.9
    assert out["lines"][1]["correction"] is not None
    assert out["lines"][2]["status"] == "ok_after_error"


def test_grade_latex_in_worker_thread():
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as ex:
        out = ex.submit(GradingPipeline().grade_latex, ["2x+3=7", "2x=10", "x=5"]).result(60)
    assert out["first_error_line"] == 1


def test_recognize_and_build_result_are_separable():
    import pickle

    from mathgrader.pipeline import build_result, grade_candidates

    latex = [r"2x+3=7", r"2x=4", r"x=2"]
    img, _ = render_page(latex, np.random.default_rng(1))
    pipe = GradingPipeline(FakeRecognizer(latex))
    bboxes, cands, size = pipe.recognize(img)
    assert size == (img.shape[1], img.shape[0]) and len(bboxes) == len(cands) == 3
    # everything handed to the worker process must be picklable, result identical to grade_image
    args = pickle.loads(pickle.dumps((cands, bboxes, size)))
    out = grade_candidates(*args)
    _check_contract(out)
    assert out["lines"][0]["bbox"] is not None
    assert [ln["status"] for ln in out["lines"]] == ["given", "ok", "ok"]
    assert build_result(None, ["a=1", "a=2"], None)["first_error_line"] == 1
    no_ocr = GradingPipeline().recognize(img)
    assert no_ocr[1] is None
    assert build_result(*no_ocr)["lines"][0]["message"].startswith("Model OCR belum")


def test_too_many_lines_rejected():
    import pytest

    from mathgrader.pipeline import MAX_LINES, TooManyLines

    boxes = [(0, i * 10, 50, 8) for i in range(MAX_LINES + 1)]
    with pytest.raises(TooManyLines):
        GradingPipeline().recognize(np.full((900, 60), 255, np.uint8), boxes)
