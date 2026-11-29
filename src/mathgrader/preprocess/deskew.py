"""Skew estimation and correction for text images."""

from __future__ import annotations

import cv2
import numpy as np

from mathgrader.preprocess.binarize import ink_mask, to_gray


def _profile_score(mask: np.ndarray, angle: float) -> float:
    h, w = mask.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rot = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST)
    prof = rot.sum(axis=1, dtype=np.float64)
    return float(np.var(prof))


def estimate_skew(img: np.ndarray, max_angle: float = 15.0, method: str = "projection") -> float:
    """Skew angle in degrees (CCW positive, as in ``cv2.getRotationMatrix2D``) to apply so the
    text becomes horizontal. ``method``: 'projection' (row-profile variance search, default) or
    'minarea' (minAreaRect on ink pixels)."""
    gray = to_gray(img)
    scale = 900.0 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = ink_mask(gray)
    if int(mask.sum()) < 255 * 20:
        return 0.0
    # smear characters horizontally so each text line becomes a continuous strip
    kw = max(3, mask.shape[1] // 25) | 1
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
    if method == "minarea":
        pts = cv2.findNonZero(mask)
        (_, _), (rw, rh), ang = cv2.minAreaRect(pts)
        if rw < rh:
            ang += 90.0
        ang = ((ang + 45) % 90) - 45  # fold into [-45, 45)
        return float(np.clip(ang, -max_angle, max_angle))
    best, best_s = 0.0, -1.0
    for a in np.arange(-max_angle, max_angle + 1e-6, 1.0):  # coarse
        s = _profile_score(mask, a)
        if s > best_s:
            best, best_s = float(a), s
    for step in (0.25, 0.05):  # refine
        center = best
        for a in np.arange(center - 4 * step, center + 4 * step + 1e-9, step):
            s = _profile_score(mask, a)
            if s > best_s:
                best, best_s = float(a), s
    return best


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate about the centre by ``angle`` degrees (CCW positive), replicating the border."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def deskew(img: np.ndarray, max_angle: float = 15.0, min_angle: float = 0.2) -> np.ndarray:
    """Estimate the skew and rotate it away (no-op for tiny angles). Same shape/dtype as input."""
    angle = estimate_skew(img, max_angle=max_angle)
    if abs(angle) < min_angle:
        return img
    return rotate(img, angle)
