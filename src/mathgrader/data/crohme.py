"""CROHME InkML -> rendered PNG line images + labels.jsonl.

python -m mathgrader.data.crohme --src data/raw/crohme --out data/crohme
"""

from __future__ import annotations

import argparse
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_inkml(path: str | Path) -> tuple[list[np.ndarray], str | None]:
    """Return (strokes as list of Nx2 float arrays, truth LaTeX or None). Namespace-agnostic."""
    root = ET.parse(path).getroot()
    strokes: list[np.ndarray] = []
    truth: str | None = None
    for el in root.iter():
        name = _local(el.tag)
        if name == "annotation" and el.get("type") == "truth" and el.text:
            if truth is None:
                truth = el.text.strip().strip("$").strip()
        elif name == "trace" and el.text:
            pts = []
            for chunk in el.text.strip().split(","):
                nums = _NUM.findall(chunk)
                if len(nums) >= 2:
                    pts.append((float(nums[0]), float(nums[1])))
            if pts:
                strokes.append(np.array(pts, dtype=np.float64))
    return strokes, truth


def render_strokes(strokes: list[np.ndarray], height: int = 96, margin: int = 12,
                   width_range: tuple[float, float] = (2.0, 4.5),
                   rng: random.Random | None = None) -> np.ndarray:
    """Render strokes to an anti-aliased grayscale image (black ink on white)."""
    rng = rng or random.Random()
    allpts = np.concatenate(strokes, axis=0)
    mn, mx = allpts.min(0), allpts.max(0)
    span = np.maximum(mx - mn, 1e-6)
    scale = (height - 2 * margin) / span[1] if span[1] > 1e-3 else 1.0
    # avoid absurdly wide images for flat single-line expressions
    scale = min(scale, 400.0 / span[0]) if span[0] * scale > 4000 else scale
    W = int(span[0] * scale) + 2 * margin
    ss = 4  # supersampling for smooth strokes
    canvas = np.full((height * ss, max(W, 8) * ss), 255, dtype=np.uint8)
    thick = max(1, round(rng.uniform(*width_range) * ss))
    for s in strokes:
        p = ((s - mn) * scale + margin) * ss
        p = p.astype(np.int32)
        if len(p) == 1:
            cv2.circle(canvas, tuple(p[0]), thick // 2, 0, -1, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [p.reshape(-1, 1, 2)], False, 0, thick, cv2.LINE_AA)
    return cv2.resize(canvas, (canvas.shape[1] // ss, height), interpolation=cv2.INTER_AREA)


def _matches(path: str, rule: str) -> bool:
    p = path.lower()
    return any(all(k in p for k in term.split("+")) for term in rule.split(",") if term)


def assign_splits(files: list[Path], train: str, val: str, test: str) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for f in sorted(files):
        s = str(f)
        if _matches(s, val):
            out["val"].append(f)
        elif _matches(s, test):
            out["test"].append(f)
        elif _matches(s, train):
            out["train"].append(f)
    return out


def convert(src: str | Path, out: str | Path, train: str = "train", val: str = "2014+test",
            test: str = "2016+test,2019+test", height: int = 96, seed: int = 0,
            max_files: int | None = None) -> dict[str, int]:
    src, out = Path(src), Path(out)
    files = list(src.rglob("*.inkml"))
    splits = assign_splits(files, train, val, test)
    counts = {}
    for split, fl in splits.items():
        if max_files:
            fl = fl[:max_files]
        d = out / split
        (d / "images").mkdir(parents=True, exist_ok=True)
        n = 0
        with (d / "labels.jsonl").open("w") as jf:
            for f in fl:
                try:
                    strokes, truth = parse_inkml(f)
                except ET.ParseError:
                    continue
                if not strokes or not truth:
                    continue
                rng = random.Random(f"{seed}-{f.name}")
                img = render_strokes(strokes, height=height, rng=rng)
                name = f"{n:06d}_{f.stem}.png"
                cv2.imwrite(str(d / "images" / name), img)
                jf.write(json.dumps({"image": f"images/{name}", "latex": truth},
                                    ensure_ascii=False) + "\n")
                n += 1
        counts[split] = n
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="dir containing InkML files (per-year subdirs)")
    ap.add_argument("--out", default="data/crohme")
    ap.add_argument("--train", default="train", help="comma list of path keywords; '+' = AND")
    ap.add_argument("--val", default="2014+test")
    ap.add_argument("--test", default="2016+test,2019+test")
    ap.add_argument("--height", type=int, default=96)
    ap.add_argument("--max-files", type=int, default=None)
    a = ap.parse_args()
    print(convert(a.src, a.out, a.train, a.val, a.test, a.height, max_files=a.max_files))


if __name__ == "__main__":
    main()
