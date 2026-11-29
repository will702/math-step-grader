"""HME100K -> shared line format (labels.jsonl). Val is carved out of train.

Expected layout (see scripts/download_hme100k.md):
  <src>/train/images/*.jpg, <src>/train/caption.txt   (name<TAB>latex tokens)
  <src>/test/images/*.jpg,  <src>/test/caption.txt

python -m mathgrader.data.hme100k --src data/raw/hme100k --out data/hme100k
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def read_captions(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, _, latex = line.partition("\t")
        if not latex:
            name, _, latex = line.partition(" ")
        rows.append((name.strip(), latex.strip()))
    return rows


def _find_images(split_dir: Path) -> Path:
    for cand in ("images", "image", "img"):
        if (split_dir / cand).is_dir():
            return split_dir / cand
    return split_dir


def _write(rows: list[tuple[str, str]], img_dir: Path, out_dir: Path, symlink: bool) -> int:
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    n = 0
    with (out_dir / "labels.jsonl").open("w", encoding="utf-8") as jf:
        for name, latex in rows:
            src = img_dir / name
            if not src.exists():
                continue
            dst = out_dir / "images" / src.name
            if not dst.exists():
                if symlink:
                    dst.symlink_to(src.resolve())
                else:
                    shutil.copy2(src, dst)
            jf.write(json.dumps({"image": f"images/{src.name}", "latex": latex},
                                ensure_ascii=False) + "\n")
            n += 1
    return n


def convert(src: str | Path, out: str | Path, val_frac: float = 0.02, seed: int = 0,
            symlink: bool = False, max_samples: int | None = None) -> dict[str, int]:
    src, out = Path(src), Path(out)
    counts = {}
    train_rows = read_captions(src / "train" / "caption.txt")
    random.Random(seed).shuffle(train_rows)
    if max_samples:
        train_rows = train_rows[:max_samples]
    n_val = int(len(train_rows) * val_frac)
    img = _find_images(src / "train")
    counts["val"] = _write(train_rows[:n_val], img, out / "val", symlink)
    counts["train"] = _write(train_rows[n_val:], img, out / "train", symlink)
    test_cap = src / "test" / "caption.txt"
    if test_cap.exists():
        test_rows = read_captions(test_cap)
        if max_samples:
            test_rows = test_rows[:max_samples]
        counts["test"] = _write(test_rows, _find_images(src / "test"), out / "test", symlink)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/hme100k")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--symlink", action="store_true", help="symlink images instead of copying")
    ap.add_argument("--max-samples", type=int, default=None)
    a = ap.parse_args()
    print(convert(a.src, a.out, a.val_frac, symlink=a.symlink, max_samples=a.max_samples))


if __name__ == "__main__":
    main()
