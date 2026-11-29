#!/usr/bin/env python
"""Generate synthetic data: OCR line images and graded multi-line pages.

Layout (default, with splits)::

    <out>/lines/{train,val,test}/images/*.png + labels.jsonl   {"image", "latex"}
    <out>/pages/{train,val,test}/images/*.png + labels.jsonl   {"image", "lines": [{"bbox","latex"}],
                                                                "first_error_line", "error_type"}
    <out>/lines/labels.jsonl, <out>/pages/labels.jsonl          union of all splits

``image`` paths are relative to the directory of the labels file. ``--no-split`` writes the
flat ``<out>/lines/images`` + ``labels.jsonl`` layout instead.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from mathgrader.data.render import RenderError, render_line, render_page
from mathgrader.data.synth_steps import make_chain, sample_problem
from mathgrader.data.tokenizer import normalize

SPLITS = (("train", 0.8), ("val", 0.1), ("test", 0.1))


def split_of(i: int, n: int, split: bool) -> str:
    if not split:
        return ""
    frac = (i + 0.5) / max(n, 1)
    acc = 0.0
    for name, p in SPLITS:
        acc += p
        if frac <= acc:
            return name
    return SPLITS[-1][0]


class Owners:
    """Each normalised LaTeX string belongs to exactly one split (first come, first served), so
    no line image/page line leaks from train into val/test."""

    def __init__(self) -> None:
        self.owner: dict[str, str] = {}

    def fits(self, latexes: list[str], split: str) -> bool:
        return all(self.owner.get(normalize(s), split) == split for s in latexes)

    def claim(self, latexes: list[str], split: str) -> None:
        for s in latexes:
            self.owner.setdefault(normalize(s), split)


MAX_TRIES = 300


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--n-pages", type=int, default=300)
    ap.add_argument("--n-lines", type=int, default=3000, help="standalone OCR line images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--error-rate", type=float, default=0.6)
    ap.add_argument("--split", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    out = Path(args.out)
    rnd = random.Random(args.seed)
    rng = np.random.default_rng(args.seed)
    stack = contextlib.ExitStack()
    files: dict[tuple[str, str], object] = {}

    def sink(kind: str, split: str):
        key = (kind, split)
        if key not in files:
            d = out / kind / split
            (d / "images").mkdir(parents=True, exist_ok=True)
            files[key] = stack.enter_context(open(d / "labels.jsonl", "w", encoding="utf-8"))  # noqa: SIM115
        return files[key], out / kind / split

    owners = Owners()  # pages go first: they are the harder constraint
    combined = {k: [] for k in ("lines", "pages")}

    # ---- pages ------------------------------------------------------------------------
    made = 0
    pbar = tqdm(total=args.n_pages, desc="pages")
    tries = 0
    while made < args.n_pages:
        split = split_of(made, args.n_pages, args.split)
        chain = sample_problem(rnd, args.error_rate)
        if len(chain.steps) < 3:
            continue
        tries += 1
        if not owners.fits(chain.steps, split) and tries < MAX_TRIES:
            continue
        tries = 0
        try:
            img, bboxes = render_page(chain.steps, rng)
        except RenderError:
            continue
        owners.claim(chain.steps, split)
        f, d = sink("pages", split)
        name = f"p{made:06d}.png"
        cv2.imwrite(str(d / "images" / name), img)
        rec = {
            "image": f"images/{name}",
            "lines": [{"bbox": list(b), "latex": s} for b, s in zip(bboxes, chain.steps, strict=True)],
            "first_error_line": chain.first_error_line,
            "error_type": chain.error_type,
            "family": chain.family,
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        combined["pages"].append({**rec, "image": f"{split + '/' if split else ''}{rec['image']}"})
        made += 1
        pbar.update(1)
    pbar.close()

    # ---- standalone line images -------------------------------------------------------
    made = 0
    pbar = tqdm(total=args.n_lines, desc="lines")
    while made < args.n_lines:
        split = split_of(made, args.n_lines, args.split)
        chain = make_chain(rnd)
        latex = rnd.choice(chain.steps)
        if not owners.fits([latex], split):
            continue
        try:
            img = render_line(latex, rng)
        except RenderError:
            continue
        owners.claim([latex], split)
        f, d = sink("lines", split)
        name = f"l{made:06d}.png"
        cv2.imwrite(str(d / "images" / name), img)
        rec = {"image": f"images/{name}", "latex": latex}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        combined["lines"].append({**rec, "image": f"{split + '/' if split else ''}{rec['image']}"})
        made += 1
        pbar.update(1)
    pbar.close()

    stack.close()
    if args.split:
        for kind, recs in combined.items():
            with open(out / kind / "labels.jsonl", "w", encoding="utf-8") as fh:
                for rec in recs:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {args.n_lines} lines and {args.n_pages} pages to {out}")


if __name__ == "__main__":
    main()
