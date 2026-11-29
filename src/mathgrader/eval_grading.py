"""Evaluate the grading stack on synthetic pages.

    python -m mathgrader.eval_grading --pages data/synth/pages/test/labels.jsonl --oracle
    python -m mathgrader.eval_grading --pages ... --ckpt checkpoints/best.pt [--gt-bbox]

``--oracle`` feeds ground-truth LaTeX to the checker (measures the checker alone); ``--ckpt``
runs the full pipeline (OCR + grading) on the page images, using GT line boxes with
``--gt-bbox`` and the line segmenter otherwise.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from mathgrader.pipeline import GradingPipeline


def iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def load_pages(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def evaluate(pages: list[dict], root: Path, pipe: GradingPipeline, oracle: bool,
             gt_bbox: bool) -> dict:  # fmt: skip
    n = len(pages)
    exact = 0
    tp = fp = fn = tn = 0
    err_pages = clean_pages = clean_fp = 0
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    seg_count_ok = 0
    ious: list[float] = []
    seg_pages = 0
    for page in pages:
        gt_lines = page["lines"]
        gt_first = page["first_error_line"]
        # ground-truth "error" label = the first erroneous line only (later lines propagate it)
        gt_err = [gt_first is not None and i == gt_first for i in range(len(gt_lines))]
        if oracle:
            out = pipe.grade_latex([ln["latex"] for ln in gt_lines])
        else:
            img = cv2.imread(str(root / page["image"]))
            if gt_bbox:
                out = pipe.grade_crops(img, [tuple(ln["bbox"]) for ln in gt_lines])
            else:
                out = pipe.grade_image(img)
                seg_pages += 1
                boxes = [tuple(ln["bbox"]) for ln in out["lines"]]
                if len(boxes) == len(gt_lines):
                    seg_count_ok += 1
                    ious.extend(iou(a, tuple(b["bbox"])) for a, b in zip(boxes, gt_lines, strict=True))
        pred_first = out["first_error_line"]
        hit = pred_first == gt_first
        exact += hit
        et = page.get("error_type") or "none"
        by_type[et][0] += hit
        by_type[et][1] += 1
        if gt_first is None:
            clean_pages += 1
            clean_fp += pred_first is not None
        else:
            err_pages += 1
        # line-level: a line is predicted "error" if it is the *first* flagged error line
        pred_err = [pred_first is not None and i == pred_first for i in range(len(out["lines"]))]
        m = min(len(pred_err), len(gt_err))
        for i in range(m):
            tp += pred_err[i] and gt_err[i]
            fp += pred_err[i] and not gt_err[i]
            fn += (not pred_err[i]) and gt_err[i]
            tn += (not pred_err[i]) and not gt_err[i]
        fn += sum(gt_err[m:])
        fp += sum(pred_err[m:])
    p, r, f = prf(tp, fp, fn)
    res = {
        "n_pages": n,
        "mode": "oracle" if oracle else ("ckpt+gt_bbox" if gt_bbox else "ckpt+segmentation"),
        "first_error_line_accuracy": exact / n if n else 0.0,
        "line_accuracy": (tp + tn) / max(tp + tn + fp + fn, 1), "line_error_precision": p, "line_error_recall": r, "line_error_f1": f,
        "error_free_page_false_positive_rate": clean_fp / clean_pages if clean_pages else 0.0,
        "n_error_free_pages": clean_pages, "n_error_pages": err_pages,
        "per_error_type": {k: {"accuracy": v[0] / v[1], "n": v[1]} for k, v in sorted(by_type.items())},
    }  # fmt: skip
    if seg_pages:
        res["segmentation_line_count_accuracy"] = seg_count_ok / seg_pages
        res["segmentation_mean_iou"] = float(np.mean(ious)) if ious else 0.0
    return res


def print_table(res: dict) -> None:
    print(f"mode: {res['mode']}   pages: {res['n_pages']} "
          f"(error pages {res['n_error_pages']}, clean {res['n_error_free_pages']})")  # fmt: skip
    rows = [
        ("first-error-line accuracy", res["first_error_line_accuracy"]),
        ("line accuracy", res["line_accuracy"]),
        ("error-line precision", res["line_error_precision"]),
        ("error-line recall", res["line_error_recall"]),
        ("error-line F1", res["line_error_f1"]),
        ("clean-page false-positive rate", res["error_free_page_false_positive_rate"]),
    ]
    if "segmentation_line_count_accuracy" in res:
        rows += [("segmentation line-count acc", res["segmentation_line_count_accuracy"]),
                 ("segmentation mean IoU", res["segmentation_mean_iou"])]  # fmt: skip
    for name, v in rows:
        print(f"  {name:<34}{v:7.3f}")
    print("  per error type (first-error-line accuracy):")
    for k, v in res["per_error_type"].items():
        print(f"    {k:<22}{v['accuracy']:7.3f}  (n={v['n']})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pages", required=True, help="pages labels.jsonl")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--oracle", action="store_true", help="use GT LaTeX (checker only)")
    g.add_argument("--ckpt", help="recognizer checkpoint (full pipeline)")
    ap.add_argument("--gt-bbox", action="store_true", help="use GT line boxes with --ckpt")
    ap.add_argument("--out", default=None, help="output JSON (default outputs/eval_grading_*.json)")
    args = ap.parse_args()
    if not args.oracle and not args.ckpt:
        ap.error("pass --oracle or --ckpt")

    labels = Path(args.pages)
    pages = load_pages(labels)
    pipe = GradingPipeline(recognizer=args.ckpt if args.ckpt else None)
    res = evaluate(pages, labels.parent, pipe, args.oracle, args.gt_bbox)
    print_table(res)
    out = Path(args.out) if args.out else Path("outputs") / f"eval_grading_{res['mode']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
