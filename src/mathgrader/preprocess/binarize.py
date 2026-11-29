"""Binarisation and shadow removal for grayscale uint8 images (ink dark, paper bright)."""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    """BGR/BGRA/gray -> gray uint8."""
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def remove_shadow(gray: np.ndarray, kernel: int | None = None) -> np.ndarray:
    """Divide by an estimated paper background (large median/dilate blur) to flatten lighting."""
    gray = to_gray(gray)
    h, w = gray.shape
    k = kernel or max(15, (min(h, w) // 8) | 1)
    k |= 1
    dil = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.medianBlur(dil, min(k, 255))
    out = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    return np.clip(out, 0, 255).astype(np.uint8)


def adaptive_gaussian(gray: np.ndarray, block: int | None = None, c: int = 10) -> np.ndarray:
    """Adaptive Gaussian threshold -> 0 (ink) / 255 (paper)."""
    gray = to_gray(gray)
    block = block or max(11, (min(gray.shape) // 6) | 1)
    block |= 1
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c
    )


def sauvola(gray: np.ndarray, window: int | None = None, k: float = 0.2, r: float = 128.0):
    """Sauvola local threshold (integral-image based) -> 0 (ink) / 255 (paper)."""
    gray = to_gray(gray)
    window = window or max(15, (min(gray.shape) // 6) | 1)
    window |= 1
    g = gray.astype(np.float64)
    mean = cv2.boxFilter(g, -1, (window, window), borderType=cv2.BORDER_REPLICATE)
    sq = cv2.boxFilter(g * g, -1, (window, window), borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    thresh = mean * (1 + k * (std / r - 1))
    return np.where(g > thresh, 255, 0).astype(np.uint8)


def binarize(gray: np.ndarray, method: str = "adaptive", remove_bg: bool = True) -> np.ndarray:
    """Shadow removal (optional) + binarisation. ``method``: adaptive | sauvola | otsu."""
    gray = to_gray(gray)
    if remove_bg:
        gray = remove_shadow(gray)
    if method == "sauvola":
        return sauvola(gray)
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return adaptive_gaussian(gray)


def ink_mask(img: np.ndarray) -> np.ndarray:
    """Boolean/uint8 mask (255 = ink) from any image, robust to shadows."""
    return (binarize(img, "adaptive") == 0).astype(np.uint8) * 255
