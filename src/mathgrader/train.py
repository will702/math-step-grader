"""Training entry point.

python -m mathgrader.train --config configs/e1_convnext_tfdec.yaml [--smoke] [--override a.b=c]
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from mathgrader.data.dataset import LatexLineDataset, collate_fn, read_jsonl
from mathgrader.data.tokenizer import Vocab, normalize
from mathgrader.evaluate import cer, exprate
from mathgrader.models.im2latex import build_model
from mathgrader.models.recognizer import pick_device

log = logging.getLogger("train")

SMOKE_OVERRIDES = {
    "model": {
        "encoder": {"pretrained": False, "img_size": 128},
        "decoder": {"d_model": 128, "layers": 1, "heads": 4, "ff": 256, "max_len": 48},
        "crnn": {"channels": [16, 32, 64, 64, 96, 96], "hidden": 64, "layers": 1,
                 "max_width": 256},
    },
    "training": {"epochs": 2, "batch_size": 8, "num_workers": 0, "eval_every": 1,
                 "max_val_samples": 16},
    "optim": {"warmup_steps": 2},
    "data": {"max_samples": 64},
}


def deep_merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = deep_merge(load_config(path.parent / parent), cfg)
    return cfg


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for ov in overrides:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------------- smoke data
_SMOKE_LATEX = [r"x^{2}+3x-5=0", r"\frac{a}{b}+c", r"\alpha+\beta=\gamma", r"2x+7=15",
                r"\sqrt{x}-1", r"a_{1}+a_{2}", r"y=3x^{2}", r"\frac{1}{2}x=4", r"x+y=10",
                r"(a+b)^{2}", r"\pi r^{2}", r"3\times 4=12"]


def make_smoke_data(root: Path, n: int = 64, seed: int = 0) -> dict[str, list[str]]:
    """Render simple mathtext lines so smoke runs need no external data."""
    import io

    from matplotlib.mathtext import math_to_image

    rng = random.Random(seed)
    paths = {}
    for split, count in (("train", n), ("val", max(8, n // 4))):
        d = root / split
        (d / "images").mkdir(parents=True, exist_ok=True)
        with (d / "labels.jsonl").open("w") as f:
            for i in range(count):
                tex = rng.choice(_SMOKE_LATEX)
                tex = tex.replace("2", str(rng.randint(1, 9)), 1) if rng.random() < 0.5 else tex
                buf = io.BytesIO()
                math_to_image(f"${tex}$", buf, dpi=rng.choice([60, 80, 100]), format="png")
                img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)
                if img.ndim == 3 and img.shape[2] == 4:  # RGBA text on transparent bg
                    alpha = img[..., 3:4].astype(np.float32) / 255
                    gray = (255 - alpha[..., 0] * 255).astype(np.uint8)
                else:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                gray = cv2.copyMakeBorder(gray, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
                cv2.imwrite(str(d / "images" / f"{i:04d}.png"), gray)
                f.write(json.dumps({"image": f"images/{i:04d}.png", "latex": tex}) + "\n")
        paths[split] = [str(d / "labels.jsonl")]
    return paths


# ----------------------------------------------------------------------------- training
def existing(paths: list[str]) -> list[str]:
    ok = [p for p in paths if Path(p).exists()]
    for p in set(paths) - set(ok):
        log.warning("missing data file skipped: %s", p)
    return ok


def lr_lambda(warmup: int, total: int, min_ratio: float = 0.01):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(total - warmup, 1)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return f


@torch.no_grad()
def validate(model, loader, vocab, device, beam: int = 1) -> dict:
    model.eval()
    preds, refs = [], []
    for batch in loader:
        out = model.predict_batch(batch["images"].to(device), batch["widths"], beam=beam, top_k=1)
        for hyps, ref in zip(out, batch["latex"], strict=True):
            preds.append(vocab.decode(hyps[0][0]) if hyps else "")
            refs.append(ref)
    return {"val_cer": cer(preds, refs), "val_exprate": exprate(preds, refs, 0)}


def save_ckpt(path: Path, model, vocab: Vocab, cfg: dict, **extra) -> None:
    torch.save({"model": model.state_dict(), "config": cfg, "vocab": vocab.tokens, **extra}, path)


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--override", nargs="*", default=[])
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(a.config)
    if a.smoke:
        cfg = deep_merge(cfg, SMOKE_OVERRIDES)
    cfg = apply_overrides(cfg, a.override)
    seed_all(int(cfg.get("seed", 0)))
    tcfg, ocfg, dcfg = cfg["training"], cfg["optim"], cfg["data"]
    name = cfg.get("name", Path(a.config).stem)
    out_dir = Path(cfg.get("output", {}).get("dir", "runs")) / (f"smoke_{name}" if a.smoke else name)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg.get("device"))
    log.info("device=%s out=%s", device, out_dir)

    train_files, val_files = existing(dcfg["train"]), existing(dcfg["val"])
    if a.smoke and not (train_files and val_files):
        log.info("smoke: generating synthetic mathtext data in %s", out_dir / "smoke_data")
        gen = make_smoke_data(out_dir / "smoke_data")
        train_files, val_files = gen["train"], gen["val"]
    if not train_files or not val_files:
        raise SystemExit("no training/validation data found; see README (data preparation)")
    max_samples = dcfg.get("max_samples")

    if dcfg.get("vocab") and Path(dcfg["vocab"]).exists():
        vocab = Vocab.load(dcfg["vocab"])
    else:
        vocab = Vocab.build((normalize(latex) for _, latex in read_jsonl(train_files)),
                            min_freq=int(dcfg.get("min_freq", 1)))
    vocab.save(out_dir / "vocab.json")
    log.info("vocab size %d", len(vocab))

    train_ds = LatexLineDataset(train_files, vocab, cfg, train=True, max_samples=max_samples)
    val_ds = LatexLineDataset(val_files, vocab, cfg, train=False,
                              max_samples=tcfg.get("max_val_samples") or max_samples)
    nw = int(tcfg.get("num_workers", 4))
    pin = device.type == "cuda"
    bs = int(tcfg.get("batch_size", 32))
    train_dl = DataLoader(train_ds, bs, shuffle=True, num_workers=nw, collate_fn=collate_fn,
                          drop_last=len(train_ds) > bs, pin_memory=pin,
                          persistent_workers=nw > 0)
    val_dl = DataLoader(val_ds, bs, shuffle=False, num_workers=nw, collate_fn=collate_fn,
                        pin_memory=pin)

    model = build_model(cfg, vocab).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("model=%s params=%.2fM train=%d val=%d", cfg["model"]["type"], n_params / 1e6,
             len(train_ds), len(val_ds))

    # The pretrained backbone gets a smaller lr (encoder_lr_mult): at the full lr its features
    # collapsed to a constant (identical output for every image), so the decoder never saw the image.
    base_lr = float(ocfg.get("lr", 3e-4))
    enc_mult = float(ocfg.get("encoder_lr_mult", 0.1))
    wd = float(ocfg.get("weight_decay", 0.01))
    groups: dict[tuple[bool, bool], list] = {}
    for n, p in model.named_parameters():
        key = (n.startswith("encoder.backbone."), p.ndim >= 2)
        groups.setdefault(key, []).append(p)
    opt = torch.optim.AdamW(
        [{"params": ps, "weight_decay": wd if dec else 0.0,
          "lr": base_lr * (enc_mult if bb else 1.0)} for (bb, dec), ps in groups.items()],
        lr=base_lr)
    epochs = int(tcfg.get("epochs", 10))
    total = epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(int(ocfg.get("warmup_steps", 500)), total))
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ls = float(tcfg.get("label_smoothing", 0.0))
    clip = float(tcfg.get("grad_clip", 1.0))
    eval_every = int(tcfg.get("eval_every", 1))
    val_beam = int(tcfg.get("val_beam", 1))

    saved_cfg = copy.deepcopy(cfg)
    metrics_path = out_dir / "metrics.csv"
    fields = ["epoch", "train_loss", "val_cer", "val_exprate", "lr", "epoch_time_s"]
    with metrics_path.open("w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()

    best = float("inf")
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for batch in tqdm(train_dl, desc=f"epoch {epoch}/{epochs}", leave=False):
            batch["images"] = batch["images"].to(device, non_blocking=True)
            batch["ids"] = batch["ids"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = model.compute_loss(batch, ls)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.detach()))
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_cer": "",
               "val_exprate": "", "lr": sched.get_last_lr()[0]}
        if epoch % eval_every == 0 or epoch == epochs:
            m = validate(model, val_dl, vocab, device, val_beam)
            row.update(m)
            if m["val_cer"] < best:
                best = m["val_cer"]
                save_ckpt(out_dir / "best.pt", model, vocab, saved_cfg, epoch=epoch,
                          val_cer=best)
        row["epoch_time_s"] = round(time.time() - t0, 1)
        with metrics_path.open("a", newline="") as f:
            csv.DictWriter(f, fields).writerow(row)
        save_ckpt(out_dir / "last.pt", model, vocab, saved_cfg, epoch=epoch)
        log.info("epoch %d %s", epoch, {k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in row.items()})
    (out_dir / "config.yaml").write_text(yaml.safe_dump(saved_cfg, sort_keys=False))
    log.info("done in %.1fs; best val_cer=%.4f", time.time() - t_start, best)
    return out_dir


if __name__ == "__main__":
    main()
