"""Metrics (CER, ExpRate, BLEU, confusions) and evaluation CLI.

python -m mathgrader.evaluate --ckpt runs/x/best.pt --data data/hme100k/test/labels.jsonl --beam 5
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import editdistance

from mathgrader.data.tokenizer import normalize, tokenize

# (reference, prediction) pairs of visually similar symbols; matched in either direction
SIMILAR_PAIRS = [(r"\alpha", "a"), ("2", "z"), ("1", "l"), ("x", r"\times"), ("0", "o"),
                 ("5", "s"), ("9", "g"), (r"\beta", "B"), ("-", "_"), ("1", "7"), ("u", "v"),
                 ("c", "("), ("t", "+"), ("q", "9"), (r"\gamma", "y"), (r"\epsilon", "E")]


def toks(s: str) -> list[str]:
    return tokenize(normalize(s))


def edit_distance(pred: str, ref: str, level: str = "token") -> int:
    if level == "char":
        return editdistance.eval(" ".join(toks(pred)).replace(" ", ""),
                                 " ".join(toks(ref)).replace(" ", ""))
    return editdistance.eval(toks(pred), toks(ref))


def cer(preds: list[str], refs: list[str], level: str = "token") -> float:
    """Corpus-level error rate: total edit distance / total reference length."""
    errs = sum(edit_distance(p, r, level) for p, r in zip(preds, refs, strict=True))
    total = sum(len(toks(r)) if level == "token" else len("".join(toks(r))) for r in refs)
    return errs / max(total, 1)


def exprate(preds: list[str], refs: list[str], max_err: int = 0) -> float:
    """Fraction of samples with at most max_err token errors (0 = exact match)."""
    ok = sum(edit_distance(p, r) <= max_err for p, r in zip(preds, refs, strict=True))
    return ok / max(len(refs), 1)


def bleu(preds: list[str], refs: list[str]) -> float:
    """Corpus BLEU-4 on space-joined normalized tokens (sacrebleu, no extra tokenization)."""
    import sacrebleu

    hyp = [" ".join(toks(p)) for p in preds]
    ref = [" ".join(toks(r)) for r in refs]
    return sacrebleu.corpus_bleu(hyp, [ref], tokenize="none").score


def align(pred: list[str], ref: list[str]) -> list[tuple[str | None, str | None]]:
    """Levenshtein alignment -> list of (ref_tok, pred_tok); None marks ins/del."""
    n, m = len(ref), len(pred)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (ref[i - 1] != pred[j - 1]))
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != pred[j - 1]):
            ops.append((ref[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append((ref[i - 1], None))
            i -= 1
        else:
            ops.append((None, pred[j - 1]))
            j -= 1
    return ops[::-1]


def confusions(preds: list[str], refs: list[str]) -> Counter:
    """Counter of substitutions {(ref_token, pred_token): count}."""
    c: Counter = Counter()
    for p, r in zip(preds, refs, strict=True):
        for rt, pt in align(toks(p), toks(r)):
            if rt is not None and pt is not None and rt != pt:
                c[(rt, pt)] += 1
    return c


def similar_symbol_report(conf: Counter) -> dict[str, int]:
    """Counts for the known look-alike pairs (both directions summed)."""
    return {f"{a} <-> {b}": conf.get((a, b), 0) + conf.get((b, a), 0) for a, b in SIMILAR_PAIRS}


def read_samples(path: str) -> list[tuple[Path, str]]:
    from mathgrader.data.dataset import read_jsonl

    return read_jsonl([path])


def evaluate(rec, samples: list[tuple[Path, str]], beam: int = 5, batch: int = 16) -> dict:
    import cv2
    import torch

    preds, refs, rows, times = [], [], [], 0.0
    rec.batch_size = batch
    for i in range(0, len(samples), batch):
        chunk = samples[i : i + batch]
        imgs = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p, _ in chunk]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = rec.predict(imgs, top_k=1, beam=beam)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times += time.perf_counter() - t0
        for (p, ref), o in zip(chunk, out, strict=True):
            pred = o[0][0] if o else ""
            preds.append(pred)
            refs.append(ref)
            rows.append({"image": str(p), "ref": " ".join(toks(ref)), "pred": " ".join(toks(pred)),
                         "token_errors": edit_distance(pred, ref)})
    conf = confusions(preds, refs)
    summary = {
        "n": len(refs),
        "cer": cer(preds, refs),
        "cer_char": cer(preds, refs, "char"),
        "exprate": exprate(preds, refs, 0),
        "exprate_le1": exprate(preds, refs, 1),
        "exprate_le2": exprate(preds, refs, 2),
        "bleu4": bleu(preds, refs),
        "latency_ms_per_sample": 1000 * times / max(len(refs), 1),
        "params_m": rec.num_params / 1e6,
        "top_confusions": [{"ref": r, "pred": p, "count": n} for (r, p), n in conf.most_common(20)],
        "similar_symbols": similar_symbol_report(conf),
    }
    if torch.cuda.is_available():
        summary["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return {"summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="labels.jsonl")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--out", default=None, help="default outputs/<run>__<dataset>")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    from mathgrader.models.recognizer import Recognizer

    ckpt = Path(a.ckpt)
    run = ckpt.parent.name if ckpt.stem in ("best", "last") else ckpt.stem
    tag = Path(a.data).parent.name
    out = Path(a.out or f"outputs/{run}__{tag}")
    out.mkdir(parents=True, exist_ok=True)
    rec = Recognizer.from_checkpoint(str(ckpt), a.device)
    samples = read_samples(a.data)[: a.max_samples]
    res = evaluate(rec, samples, beam=a.beam, batch=a.batch)
    res["summary"].update({"run": run, "dataset": tag, "beam": a.beam, "ckpt": str(ckpt)})
    (out / "summary.json").write_text(json.dumps(res["summary"], indent=2, ensure_ascii=False))
    with (out / "per_sample.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "ref", "pred", "token_errors"])
        w.writeheader()
        w.writerows(res["rows"])
    s = res["summary"]
    print(json.dumps({k: v for k, v in s.items() if k not in ("top_confusions", "similar_symbols")},
                     indent=2))
    print("top confusions:", [(c["ref"], c["pred"], c["count"]) for c in s["top_confusions"][:5]])
    print("written to", out)


if __name__ == "__main__":
    main()
