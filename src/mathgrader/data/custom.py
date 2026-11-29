"""Custom photographed handwriting: crop annotated lines into the shared line format.

Input  data/custom/labels.jsonl, one record per photo:
  {"image": "p1.jpg", "lines": [{"bbox": [x, y, w, h], "latex": "..."}], "first_error_line": 2}
Output <out>/labels.jsonl + <out>/images/*.png  ({"image", "latex"} per line)

python -m mathgrader.data.custom --src data/custom --out data/custom_lines
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def load_custom(src: str | Path) -> list[dict]:
    src = Path(src)
    recs = []
    with (src / "labels.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                rec["path"] = str(src / rec["image"])
                recs.append(rec)
    return recs


def crop_line(gray, bbox, pad: int = 4):
    x, y, w, h = [int(v) for v in bbox]
    H, W = gray.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    return gray[y0:y1, x0:x1]


def export_lines(src: str | Path, out: str | Path, pad: int = 4) -> int:
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    n = 0
    with (out / "labels.jsonl").open("w", encoding="utf-8") as jf:
        for ri, rec in enumerate(load_custom(src)):
            gray = cv2.imread(rec["path"], cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            for li, ln in enumerate(rec.get("lines", [])):
                crop = crop_line(gray, ln["bbox"], pad)
                if crop.size == 0:
                    continue
                name = f"{ri:04d}_{li:02d}.png"
                cv2.imwrite(str(out / "images" / name), crop)
                jf.write(json.dumps({"image": f"images/{name}", "latex": ln["latex"]},
                                    ensure_ascii=False) + "\n")
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="data/custom")
    ap.add_argument("--out", default="data/custom_lines")
    ap.add_argument("--pad", type=int, default=4)
    a = ap.parse_args()
    print(export_lines(a.src, a.out, a.pad), "lines exported")


if __name__ == "__main__":
    main()
