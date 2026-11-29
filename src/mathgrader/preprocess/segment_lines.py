"""Split a photo/scan of a handwritten page into text lines.

Pipeline: shadow removal -> ink mask -> skew estimate -> row projection profile (smoothed) ->
bands -> merge bands separated by small gaps (fractions / superscripts) -> connected components
decide the final boxes (components spanning bands merge them; small stray components such as
fraction bars or dots are absorbed by the nearest band) -> padding.
"""

from __future__ import annotations

import cv2
import numpy as np

from mathgrader.preprocess.binarize import remove_shadow, to_gray
from mathgrader.preprocess.deskew import estimate_skew

BBox = tuple[int, int, int, int]
_MAX_DIM = 1800


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    sr = remove_shadow(gray)
    t, _ = cv2.threshold(sr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = min(t, 200.0)
    mask = (sr < thr).astype(np.uint8)
    # drop salt noise
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < 6)
    small = small[small != 0]
    if len(small):
        mask[np.isin(lab, small)] = 0
    return mask


def _bands(profile: np.ndarray, thr: float) -> list[list[int]]:
    on = profile > thr
    bands: list[list[int]] = []
    start = None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            bands.append([start, i - 1])
            start = None
    if start is not None:
        bands.append([start, len(on) - 1])
    return bands


def _merge_close(bands: list[list[int]], max_gap: float) -> list[list[int]]:
    out: list[list[int]] = []
    for b in bands:
        if out and b[0] - out[-1][1] - 1 <= max_gap:
            out[-1][1] = b[1]
        else:
            out.append(list(b))
    return out


def segment_lines(img: np.ndarray) -> list[BBox]:
    """Return ``(x, y, w, h)`` of each text line, top to bottom, in ``img`` coordinates."""
    gray = to_gray(img)
    H0, W0 = gray.shape
    scale = min(1.0, _MAX_DIM / max(H0, W0))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    mask = _ink_mask(gray)
    if mask.sum() < 20:
        return []

    angle = estimate_skew(gray)
    rot_m = None
    if abs(angle) >= 0.3:
        rot_m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        mask = cv2.warpAffine(mask, rot_m, (w, h), flags=cv2.INTER_NEAREST)

    # --- projection bands --------------------------------------------------------------
    prof = mask.sum(axis=1).astype(np.float32)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 0), 1.2, sigmaY=1.2).ravel()
    bands = _bands(prof, 0.5)
    if not bands:
        return []
    med = float(np.median([b[1] - b[0] + 1 for b in bands]))
    bands = _merge_close(bands, max(2.0, 0.08 * med))
    med = float(np.median([b[1] - b[0] + 1 for b in bands]))
    bands = _merge_close(bands, 0.3 * med)

    # --- connected components: merge spanning bands, absorb strays ---------------------
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    parent = list(range(len(bands)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def band_of(y0: int, y1: int) -> list[int]:
        return [i for i, b in enumerate(bands) if y0 <= b[1] and y1 >= b[0]]

    comps = []
    for c in range(1, n):
        x, y, cw, ch, area = stats[c]
        comps.append((int(x), int(y), int(cw), int(ch), int(area)))
        hit = band_of(int(y), int(y + ch - 1))
        for i in hit[1:]:
            parent[find(i)] = find(hit[0])

    groups: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for comp in comps:
        x, y, cw, ch, area = comp
        hit = band_of(y, y + ch - 1)
        if hit:
            g = find(hit[0])
        else:  # stray component in a gap: nearest band
            cy = y + ch / 2
            dists = [min(abs(cy - b[0]), abs(cy - b[1])) for b in bands]
            g = find(int(np.argmin(dists)))
        groups.setdefault(g, []).append(comp)

    boxes: list[tuple[int, int, int, int, int]] = []  # x0, y0, x1, y1, ink
    for cs in groups.values():
        x0 = min(c[0] for c in cs)
        y0 = min(c[1] for c in cs)
        x1 = max(c[0] + c[2] for c in cs)
        y1 = max(c[1] + c[3] for c in cs)
        boxes.append((x0, y0, x1, y1, sum(c[4] for c in cs)))
    boxes.sort(key=lambda b: b[1])
    # drop specks that are far smaller than a text line
    heights = [b[3] - b[1] for b in boxes]
    medh = float(np.median(heights))
    boxes = [b for b in boxes if not (b[4] < 25 and (b[3] - b[1]) < 0.4 * medh)]

    out: list[BBox] = []
    for x0, y0, x1, y1, _ in boxes:
        pad = max(2, round(0.08 * (y1 - y0)))
        corners = np.array(
            [[x0 - pad, y0 - pad], [x1 + pad, y0 - pad], [x1 + pad, y1 + pad],
             [x0 - pad, y1 + pad]],
            dtype=np.float32,
        )  # fmt: skip
        if rot_m is not None:  # back to the unrotated frame
            inv = cv2.invertAffineTransform(rot_m)
            corners = corners @ inv[:, :2].T + inv[:, 2]
        corners /= scale
        bx0 = int(max(np.floor(corners[:, 0].min()), 0))
        by0 = int(max(np.floor(corners[:, 1].min()), 0))
        bx1 = int(min(np.ceil(corners[:, 0].max()), W0))
        by1 = int(min(np.ceil(corners[:, 1].max()), H0))
        out.append((bx0, by0, bx1 - bx0, by1 - by0))
    return sorted(out, key=lambda b: b[1])


def crop_lines(img: np.ndarray, bboxes: list[BBox]) -> list[np.ndarray]:
    """Crop each bbox from ``img`` and return grayscale uint8 crops."""
    gray = to_gray(img)
    return [np.ascontiguousarray(gray[y : y + h, x : x + w]) for x, y, w, h in bboxes]
