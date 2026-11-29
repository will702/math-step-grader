"""Render LaTeX lines / pages to hand-written-looking grayscale images via matplotlib mathtext.

mathtext supports a LaTeX subset; :func:`to_mathtext` rewrites a few common constructs and
:func:`render_line` raises :class:`RenderError` for anything it still cannot render (callers skip).
"""

from __future__ import annotations

import re

import cv2
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

FONTSETS = ("cm", "stix", "stixsans", "dejavusans", "dejavuserif")
_PARSER = MathTextParser("agg")


class RenderError(ValueError):
    """The LaTeX cannot be rendered by mathtext."""


def to_mathtext(latex: str) -> str:
    """Rewrite constructs mathtext lacks; wrap in ``$...$``."""
    s = latex.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\displaystyle", "").replace("\\leqslant", "\\leq").replace("\\geqslant", "\\geq")
    s = s.replace("\\lor", "\\vee ").replace("\\qquad", "\\quad\\quad")
    s = s.replace("\\implies", "\\Rightarrow").replace("\\iff", "\\Leftrightarrow")
    s = re.sub(r"\\text\{\s*(atau|or)\s*\}", r"\\;\\mathrm{\1}\\;", s)
    s = re.sub(r"\\(?:text|textrm|mbox)\{", r"\\mathrm{", s)
    s = s.replace("$", "")
    return f"${s}$"


def _line_ink(latex: str, fontset: str, size: float, dpi: int = 100) -> np.ndarray:
    try:
        with mpl.rc_context({"mathtext.fontset": fontset}):
            r = _PARSER.parse(to_mathtext(latex), dpi=dpi, prop=FontProperties(size=size))
    except Exception as e:  # mathtext raises various ParseFatalException types
        raise RenderError(str(e).splitlines()[0] if str(e) else "mathtext error") from e
    return np.asarray(r.image, dtype=np.uint8)  # 255 = ink


def _elastic(ink: np.ndarray, rng: np.random.Generator, amp: float, sigma: float) -> np.ndarray:
    h, w = ink.shape
    dx = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
    dy = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
    norm = max(float(np.abs(dx).max()), 1e-6)
    dx, dy = dx / norm * amp, dy / norm * amp
    # slow baseline wobble
    phase = rng.uniform(0, 2 * np.pi)
    dy = dy + (amp * 0.8) * np.sin(np.linspace(0, rng.uniform(1.5, 4), w) + phase)[None, :]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(
        ink, xx + dx.astype(np.float32), yy + dy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )


def render_line(
    latex: str,
    rng: np.random.Generator,
    fontset: str | None = None,
    size: float | None = None,
    pad: int | None = None,
) -> np.ndarray:
    """Render one line to a grayscale uint8 image (dark ink on white), tightly padded."""
    fontset = fontset or str(rng.choice(FONTSETS))
    size = size or float(rng.uniform(22, 38))
    ink = _line_ink(latex, fontset, size)
    if ink.size == 0 or ink.max() == 0:
        raise RenderError("empty render")
    # slight rotation
    ph, pw = int(ink.shape[0] * 0.4) + 6, 12
    ink = cv2.copyMakeBorder(ink, ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=0)
    h, w = ink.shape
    ang = float(rng.normal(0, 1.2))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    ink = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_LINEAR)
    # hand-drawn-ish jitter and stroke thickness
    ink = _elastic(ink, rng, amp=float(rng.uniform(0.8, 2.2)), sigma=float(rng.uniform(5, 10)))
    k = int(rng.choice([0, 0, 1, 1, 2]))
    if k:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        ink = cv2.dilate(ink, ker) if rng.random() < 0.65 else cv2.erode(ink, ker)
    if rng.random() < 0.5:
        ink = cv2.GaussianBlur(ink, (0, 0), float(rng.uniform(0.3, 0.9)))
    # ink colour (pen vs pencil), then crop to content with padding
    depth = float(rng.uniform(0.7, 1.0))
    gray = (255 - ink.astype(np.float32) * depth).clip(0, 255).astype(np.uint8)
    ys, xs = np.where(ink > 40)
    if len(ys) == 0:
        raise RenderError("empty render")
    pad = int(rng.integers(3, 9)) if pad is None else pad
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, h)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)
    return np.ascontiguousarray(gray[y0:y1, x0:x1])


def render_page(
    latex_lines: list[str], rng: np.random.Generator, width: int | None = None
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Compose lines on a paper-like background. Returns ``(img_bgr, bboxes)`` where each
    bbox ``(x, y, w, h)`` tightly covers the ink of the corresponding line. Lines that cannot be
    rendered raise :class:`RenderError` (page and labels must stay aligned)."""
    fontset = str(rng.choice(FONTSETS))  # one writer / style per page
    base_size = float(rng.uniform(24, 34))
    lines = [
        render_line(
            s, rng, fontset=fontset, size=base_size * float(rng.uniform(0.92, 1.08)), pad=2
        )
        for s in latex_lines
    ]
    width = width or int(rng.integers(max(900, max(ln.shape[1] for ln in lines) + 200), 1500))
    left, top = int(rng.integers(50, 160)), int(rng.integers(40, 120))
    bottom = int(rng.integers(40, 120))
    gaps = [int(ln.shape[0] * rng.uniform(0.7, 1.4)) + 14 for ln in lines]
    height = top + sum(ln.shape[0] for ln in lines) + sum(gaps) + bottom
    page = np.full((height, width), 255.0, np.float32)
    bboxes: list[tuple[int, int, int, int]] = []
    y = top
    for ln, gap in zip(lines, gaps, strict=True):
        x = left + int(rng.integers(-10, 25))
        h, w = ln.shape
        w = min(w, width - x - 5)
        page[y : y + h, x : x + w] *= ln[:, :w].astype(np.float32) / 255.0
        half = 255.0 - 0.35 * (255.0 - float(ln.min()))  # relative: pencil lines are faint
        ys, xs = np.where(ln[:, :w] < half)
        if len(ys) == 0:
            ys, xs = np.array([0, h - 1]), np.array([0, w - 1])
        bboxes.append(
            (int(x + xs.min()), int(y + ys.min()), int(xs.max() - xs.min() + 1),
             int(ys.max() - ys.min() + 1))
        )  # fmt: skip
        y += h + gap
    # paper colour + lighting
    tint = np.array([rng.uniform(215, 250), rng.uniform(225, 252), rng.uniform(228, 255)])
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    grad = ((xx / width - 0.5) * np.cos(ang) + (yy / height - 0.5) * np.sin(ang)) * rng.uniform(
        0.05, 0.35
    )
    light = 1.0 - np.abs(grad) * 0.6 + grad * 0.2
    if rng.random() < 0.5:  # soft shadow band
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        r = rng.uniform(0.3, 0.8) * max(width, height)
        light *= 1.0 - rng.uniform(0.1, 0.3) * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / r**2))
    noise = cv2.GaussianBlur(rng.standard_normal((height, width)).astype(np.float32), (0, 0), 1.2)
    out = np.empty((height, width, 3), np.float32)
    for c in range(3):  # tint is RGB; output BGR
        out[..., 2 - c] = page / 255.0 * tint[c] * light + noise * rng.uniform(0.5, 2.5)
    img = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        q = int(rng.integers(55, 95))
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return img, bboxes
