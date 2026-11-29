import cv2
import numpy as np

from mathgrader.data.render import render_page
from mathgrader.preprocess.augment import build_preprocess, build_train_aug
from mathgrader.preprocess.binarize import adaptive_gaussian, binarize, remove_shadow, sauvola
from mathgrader.preprocess.deskew import deskew, estimate_skew, rotate


def _line_img() -> np.ndarray:
    img = np.full((64, 300), 235, np.uint8)
    cv2.putText(img, "2x+3=7 (x-2)", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 30, 2)
    return img


def test_binarize_shapes_dtypes():
    g = _line_img()
    for out in (adaptive_gaussian(g), sauvola(g), binarize(g, "otsu"), remove_shadow(g)):
        assert out.shape == g.shape and out.dtype == np.uint8
    b = binarize(g)
    assert set(np.unique(b)) <= {0, 255} and (b == 0).sum() > 50


def test_shadow_removal_flattens_gradient():
    g = _line_img().astype(np.float32)
    g *= np.linspace(0.45, 1.0, g.shape[1])[None, :]
    out = remove_shadow(g.astype(np.uint8))
    bg = out[:8]
    assert bg.mean() > 220 and abs(bg[:, :60].mean() - bg[:, -60:].mean()) < 15


def test_augment_pipelines():
    g = _line_img()
    cfg = {
        "preprocess": {"adaptive_threshold": True, "deskew": True},
        "augment": {"elastic": True, "lighting": True, "blur": True, "jpeg": True,
                    "perspective": True, "rotate": True},
    }  # fmt: skip
    aug, pre = build_train_aug(cfg), build_preprocess(cfg)
    for _ in range(5):
        a = aug(g)
        assert a.shape == g.shape and a.dtype == np.uint8
    p = pre(g)
    assert p.shape == g.shape and p.dtype == np.uint8
    assert np.array_equal(build_train_aug({})(g), g)  # all toggles off -> identity
    assert np.array_equal(build_preprocess({})(g), g)


LONG = [
    r"2x+3=7 \Rightarrow 2x+3-3=7-3 \Rightarrow 2x=4",
    r"\frac{x+1}{2}=3 \Rightarrow x+1=6 \Rightarrow x=5 \quad (x-2)(x-3)=0",
    r"x^{2}-5x+6=0 \Rightarrow (x-2)(x-3)=0 \Rightarrow x=2 \; x=3",
    r"3(x+2)=9 \Rightarrow 3x+6=9 \Rightarrow 3x=3 \Rightarrow x=1",
    r"y=2x+1 \Rightarrow 2x+3=7",
]


def test_deskew_recovers_rotation():
    # the renderer jitters every line a little, so compare against the unrotated page
    for seed in (0, 1, 3):
        img, _ = render_page(LONG, np.random.default_rng(seed), width=1400)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        base = estimate_skew(gray)
        for angle in (4.0, -3.0, 1.5):
            skewed = rotate(gray, angle)
            est = estimate_skew(skewed)
            assert abs((est - base) + angle) < 1.0, (seed, angle, est, base)
            fixed = deskew(skewed)
            assert fixed.shape == skewed.shape and fixed.dtype == np.uint8
            assert abs(estimate_skew(fixed) - base) < 1.0


def test_dataset_augments_before_preprocess(tmp_path):
    import cv2

    from mathgrader.data import dataset as ds
    from mathgrader.data.tokenizer import Vocab

    cv2.imwrite(str(tmp_path / "a.png"), np.full((20, 40), 200, np.uint8))
    (tmp_path / "labels.jsonl").write_text('{"image": "a.png", "latex": "x"}\n')
    order = []
    d = ds.LatexLineDataset([str(tmp_path / "labels.jsonl")], Vocab.build(["x"]),
                            {"model": {"type": "im2latex", "encoder": {"img_size": 32}}},
                            train=True)
    d.aug = lambda g: order.append("aug") or g
    d.pre = lambda g: order.append("pre") or g
    d[0]
    assert order == ["aug", "pre"]
