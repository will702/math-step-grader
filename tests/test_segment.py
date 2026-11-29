import numpy as np

from mathgrader.data.render import render_line, render_page
from mathgrader.preprocess.segment_lines import crop_lines, segment_lines

LINES = [
    r"2x+3=7",
    r"2x=7-3",
    r"\frac{x+1}{2}=3 \Rightarrow x=5",
    r"x^{2}-5x+6=0",
    r"(x-2)(x-3)=0",
    r"x=\frac{3}{2}",
]


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter)


def test_segment_30_pages():
    good = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(4, 7))
        img, gt = render_page(LINES[:n], rng)
        pred = segment_lines(img)
        if len(pred) == n and all(iou(p, g) > 0.5 for p, g in zip(pred, gt, strict=True)):
            good += 1
    assert good / 30 >= 0.9, good


def test_crop_lines_and_gray_input():
    rng = np.random.default_rng(0)
    img, _ = render_page(LINES[:4], rng)
    boxes = segment_lines(img[:, :, 0])  # gray input works too
    crops = crop_lines(img, boxes)
    assert len(crops) == len(boxes) == 4
    assert all(c.ndim == 2 and c.dtype == np.uint8 and c.size > 0 for c in crops)


def test_blank_page_and_render_line():
    assert segment_lines(np.full((200, 300, 3), 240, np.uint8)) == []
    ln = render_line(r"\frac{1}{2}", np.random.default_rng(1))
    assert ln.ndim == 2 and ln.dtype == np.uint8
