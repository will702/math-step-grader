"""Albumentations pipelines operating on grayscale uint8 HxW arrays.

``build_train_aug(cfg)`` / ``build_preprocess(cfg)`` return callables ``f(img) -> img``.
cfg example::

    {"preprocess": {"adaptive_threshold": True, "deskew": True},
     "augment": {"elastic": True, "lighting": True, "blur": True, "jpeg": True,
                 "perspective": True, "rotate": True}}

The helper ``_mk`` drops/renames kwargs the installed albumentations version doesn't accept
(e.g. ``fill`` vs ``value``, ``alpha_affine`` removed in 2.x).
"""

from __future__ import annotations

import inspect
import random
from collections.abc import Callable
from typing import Any

import albumentations as A
import cv2
import numpy as np

from mathgrader.preprocess.binarize import binarize, remove_shadow, to_gray
from mathgrader.preprocess.deskew import deskew

Aug = Callable[[np.ndarray], np.ndarray]


def _mk(cls_name: str, /, **kw: Any) -> A.BasicTransform:
    """Instantiate ``A.<cls_name>`` keeping only kwargs supported by the installed version."""
    cls = getattr(A, cls_name)
    params = inspect.signature(cls.__init__).parameters
    if "fill" in kw and "fill" not in params and "value" in params:
        kw["value"] = kw.pop("fill")
    if "fill" in kw and "fill" not in params:
        kw.pop("fill")
    return cls(**{k: v for k, v in kw.items() if k in params})


def _section(cfg: dict | None, key: str) -> dict:
    return dict((cfg or {}).get(key, {}) or {})


# --------------------------------------------------------------------------------------------
# custom photometric effects (numpy, grayscale)
# --------------------------------------------------------------------------------------------


def _paper_texture(img: np.ndarray, **_: Any) -> np.ndarray:
    h, w = img.shape[:2]
    noise = np.random.randn(max(h // 4, 2), max(w // 4, 2)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    grain = np.random.randn(h, w).astype(np.float32) * 0.3
    amp = random.uniform(2.0, 6.0)
    out = img.astype(np.float32) + amp * (noise + grain)
    return np.clip(out, 0, 255).astype(np.uint8)


def _gradient(img: np.ndarray, **_: Any) -> np.ndarray:
    h, w = img.shape[:2]
    ang = random.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = (xx / max(w, 1) - 0.5) * np.cos(ang) + (yy / max(h, 1) - 0.5) * np.sin(ang)
    out = img.astype(np.float32) * (1.0 + random.uniform(0.1, 0.4) * g)
    return np.clip(out, 0, 255).astype(np.uint8)


def _ensure_2d(fn: Callable[[np.ndarray], np.ndarray]) -> Aug:
    def wrapped(img: np.ndarray) -> np.ndarray:
        g = to_gray(img)
        out = fn(g)
        if out.ndim == 3:
            out = out[..., 0]
        return np.ascontiguousarray(out.astype(np.uint8))

    return wrapped


def build_train_aug(cfg: dict | None = None) -> Aug:
    """Training-time augmentation. ``cfg`` is the full config or its ``augment`` section."""
    aug = _section(cfg, "augment") if cfg and "augment" in cfg else dict(cfg or {})
    ts: list[A.BasicTransform] = []
    if aug.get("rotate", False):
        ts.append(_mk("Rotate", limit=(-3, 3), border_mode=cv2.BORDER_CONSTANT, fill=255, p=0.5))
    if aug.get("perspective", False):
        ts.append(
            _mk("Perspective", scale=(0.01, 0.04), border_mode=cv2.BORDER_CONSTANT, fill=255,
                p=0.3)
        )  # fmt: skip
    if aug.get("elastic", False):
        ts.append(
            _mk("ElasticTransform", alpha=20, sigma=6, border_mode=cv2.BORDER_CONSTANT, fill=255,
                p=0.4)
        )  # fmt: skip
    if aug.get("lighting", False):
        ts += [
            _mk("RandomBrightnessContrast", brightness_limit=(-0.25, 0.2),
                contrast_limit=(-0.3, 0.2), p=0.6),
            _mk("RandomShadow", shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2),
                shadow_dimension=5, shadow_intensity_range=(0.3, 0.6), p=0.3),
            _mk("Lambda", image=_paper_texture, name="paper_texture", p=0.4),
            _mk("Lambda", image=_gradient, name="light_gradient", p=0.4),
            _mk("RandomGamma", gamma_limit=(70, 140), p=0.3),
        ]  # fmt: skip
    if aug.get("blur", False):
        ts.append(
            A.OneOf(
                [_mk("GaussianBlur", blur_limit=(3, 5), p=1.0), _mk("MotionBlur", blur_limit=5,
                                                                    p=1.0)],
                p=0.3,
            )
        )  # fmt: skip
    if aug.get("jpeg", False):
        ts.append(_mk("ImageCompression", quality_range=(35, 90), p=0.4))
    if aug.get("noise", False):
        ts.append(_mk("GaussNoise", std_range=(0.02, 0.06), p=0.3))
    pipe = A.Compose(ts)
    return _ensure_2d(lambda g: pipe(image=g)["image"])


def build_preprocess(cfg: dict | None = None) -> Aug:
    """Deterministic preprocessing. ``cfg`` is the full config or its ``preprocess`` section.

    Toggles: ``deskew``, ``adaptive_threshold`` (``binarize_method``: adaptive|sauvola|otsu), and
    ``remove_shadow`` (soft flattening without binarising).
    """
    pre = _section(cfg, "preprocess") if cfg and "preprocess" in cfg else dict(cfg or {})
    steps: list[Aug] = []
    if pre.get("deskew", False):
        steps.append(deskew)
    if pre.get("adaptive_threshold", False):
        method = pre.get("binarize_method", "adaptive")
        steps.append(lambda g: binarize(g, method))
    elif pre.get("remove_shadow", False):
        steps.append(remove_shadow)

    def run(img: np.ndarray) -> np.ndarray:
        out = to_gray(img)
        for s in steps:
            out = s(out)
        return out

    return run
