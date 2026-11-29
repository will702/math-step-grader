"""End-to-end pipeline: page photo -> line crops -> LaTeX (top-k) -> graded steps.

``GradingPipeline.grade_image`` / ``grade_latex`` return a JSON-serialisable dict (the API
contract)::

    {"image_size": [w, h] | None, "first_error_line": int | None, "num_lines": int,
     "lines": [{"index", "bbox": [x, y, w, h] | None, "latex", "confidence": float | None,
                "candidates": [{"latex", "prob"}], "used_alternative": bool,
                "status": "given" | "ok" | "error" | "ok_after_error" | "unparseable",
                "message": str, "correction": str | None}]}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mathgrader.grading.checker import GradeResult, grade_steps
from mathgrader.grading.corrector import suggest_correction
from mathgrader.preprocess.augment import build_preprocess
from mathgrader.preprocess.segment_lines import crop_lines, segment_lines

NO_OCR_MESSAGE = "Model OCR belum dimuat — edit LaTeX manual"
MAX_LINES = 50
MAX_LINE_CHARS = 500

Candidates = list[tuple[str, float]]


class TooManyLines(ValueError):
    """The page segments into more than ``MAX_LINES`` lines."""


def build_result(
    bboxes: list | None,
    candidates: list[Candidates] | list[str] | None,
    image_size: tuple[int, int] | None,
) -> dict:
    """Grade recognised lines and assemble the API dict. Pure and picklable (runs in a worker
    process): ``candidates`` is a list of top-k candidate lists (or plain LaTeX strings), or
    ``None`` when no OCR model is loaded (every line is then reported as unreadable)."""
    size = [int(image_size[0]), int(image_size[1])] if image_size else None
    if candidates is None:
        lines = [
            {
                "index": i, "bbox": [int(v) for v in b], "latex": "", "confidence": None,
                "candidates": [], "used_alternative": False, "status": "unparseable",
                "message": NO_OCR_MESSAGE, "correction": None,
            }
            for i, b in enumerate(bboxes or [])
        ]  # fmt: skip
        return {"image_size": size, "first_error_line": None, "num_lines": len(lines),
                "lines": lines}  # fmt: skip
    if not candidates:
        return {"image_size": size, "first_error_line": None, "num_lines": 0, "lines": []}
    if candidates and isinstance(candidates[0], str):
        items: Any = [str(c)[:MAX_LINE_CHARS] for c in candidates]
    else:
        items = [
            [(str(t)[:MAX_LINE_CHARS], float(p)) for t, p in c] or [("", 0.0)] for c in candidates
        ]
    return _assemble(grade_steps(items), bboxes, size)


def grade_candidates(
    candidates: list[Candidates] | list[str],
    bboxes: list | None = None,
    image_size: tuple[int, int] | None = None,
) -> dict:
    """Module-level entry point for the API's grading process pool."""
    return build_result(bboxes, candidates, image_size)


def _assemble(res: GradeResult, bboxes: list | None, size: list[int] | None) -> dict:
    out_lines: list[dict] = []
    for ln in res.lines:
        correction = None
        if ln.status == "error" and ln.ref_index is not None:
            correction = suggest_correction(res.lines[ln.ref_index].latex, ln.latex)
        cands = [{"latex": t, "prob": float(p)} for t, p in ln.candidates]
        if not cands:
            cands = [{"latex": ln.latex, "prob": 1.0}]
        out_lines.append(
            {
                "index": ln.index,
                "bbox": [int(v) for v in bboxes[ln.index]] if bboxes else None,
                "latex": ln.latex,
                "confidence": None if ln.confidence is None else float(ln.confidence),
                "candidates": cands,
                "used_alternative": bool(ln.used_alternative),
                "status": ln.status,
                "message": ln.message,
                "correction": correction,
            }
        )
    return {
        "image_size": size,
        "first_error_line": res.first_error_line,
        "num_lines": len(out_lines),
        "lines": out_lines,
    }




class GradingPipeline:
    """``recognizer``: object with ``predict(images, top_k) -> [[(latex, prob), ...], ...]``,
    or a checkpoint path (loaded lazily with ``mathgrader.models.recognizer.Recognizer``)."""

    def __init__(self, recognizer: Any = None, preprocess_cfg: dict | None = None, top_k: int = 3):
        if isinstance(recognizer, (str, Path)):
            from mathgrader.models.recognizer import Recognizer  # lazy: needs torch

            recognizer = Recognizer.from_checkpoint(str(recognizer))
        self.recognizer = recognizer
        self.top_k = top_k
        self.preprocess = build_preprocess(preprocess_cfg or {})

    # ------------------------------------------------------------------ public API
    def grade_latex(self, lines: list[str]) -> dict:
        """Grade already-transcribed LaTeX lines."""
        return build_result(None, [str(s) for s in lines], None)

    def recognize(
        self, img: np.ndarray, bboxes: list[tuple[int, int, int, int]] | None = None
    ) -> tuple[list, list[Candidates] | None, tuple[int, int]]:
        """Segment (unless ``bboxes`` given) and OCR a photo: ``(bboxes, candidates, (w, h))``.
        ``candidates`` is ``None`` when no recognizer is loaded. Grading is separate
        (:func:`build_result`) so it can run in a sandboxed worker process."""
        h, w = img.shape[:2]
        if bboxes is None:
            bboxes = segment_lines(img)
        if len(bboxes) > MAX_LINES:
            raise TooManyLines(f"Terlalu banyak baris ({len(bboxes)}); maksimum {MAX_LINES}.")
        if self.recognizer is None:
            return bboxes, None, (w, h)
        if not bboxes:
            return bboxes, [], (w, h)
        crops = [self.preprocess(c) for c in crop_lines(img, bboxes)]
        cands = self.recognizer.predict(crops, top_k=self.top_k)
        cands = [[(str(t), float(p)) for t, p in c] or [("", 0.0)] for c in cands]
        return bboxes, cands, (w, h)

    def grade_image(self, img: np.ndarray) -> dict:
        """Grade a BGR (or gray) photo of a handwritten solution."""
        return build_result(*self.recognize(img))

    def grade_crops(self, img: np.ndarray, bboxes: list[tuple[int, int, int, int]]) -> dict:
        """Recognise + grade given line boxes (e.g. ground-truth boxes)."""
        h, w = img.shape[:2]
        if not bboxes:
            return build_result(bboxes, [], (w, h))
        bb, cands, size = self.recognize(img, bboxes)
        return build_result(bb, cands, size)
