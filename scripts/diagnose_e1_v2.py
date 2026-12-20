"""Diagnosa: apakah model E1 benar-benar memakai gambar?

    uv run python scripts/diagnose_e1.py --ckpt runs/e1_overfit2/last.pt

Mencetak (1) loss dengan gambar asli vs gambar tertukar vs kosong, (2) loss FP32 vs FP16,
(3) beberapa tebakan vs jawaban, dan menyimpan gambar yang benar-benar masuk ke model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from mathgrader.data.dataset import IMAGENET_MEAN, IMAGENET_STD, LatexLineDataset, collate_fn
from mathgrader.data.tokenizer import Vocab
from mathgrader.models.im2latex import build_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/e1_overfit2/last.pt")
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg, vocab = ck["config"], Vocab(ck["vocab"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, vocab)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()

    files = [p for p in cfg["data"]["train"] if Path(p).exists()]
    ds = LatexLineDataset(files, vocab, cfg, train=False, max_samples=cfg["data"].get("max_samples"))
    batch = collate_fn([ds[i] for i in range(min(a.n, len(ds)))])
    imgs, ids = batch["images"].to(dev), batch["ids"].to(dev)
    print(f"model={type(model).__name__} epoch={ck.get('epoch')} sampel={len(ds)} "
          f"gambar min/max={imgs.min().item():.2f}/{imgs.max().item():.2f}")

    def loss_of(images: torch.Tensor, amp: bool = False) -> float:
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            return float(model.compute_loss({"images": images, "ids": ids}, 0.0))

    white = torch.empty_like(imgs)
    white[:] = torch.tensor((1.0 - IMAGENET_MEAN) / IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    print("\n[1] loss (teacher forcing, mode eval)")
    print(f"  gambar asli       : {loss_of(imgs):.3f}")
    print(f"  gambar tertukar   : {loss_of(imgs.roll(1, 0)):.3f}")
    print(f"  gambar putih      : {loss_of(white):.3f}")
    print("  -> kalau 'asli' ~ 'tertukar', model mengabaikan gambar")

    with torch.no_grad():
        mem = model.encoder(imgs)
    print(f"\n[1b] memori encoder: shape={tuple(mem.shape)} std_antar_gambar={mem.std(0).mean().item():.5f} "
          f"std_total={mem.std().item():.4f} nan={bool(torch.isnan(mem).any())}")
    print("[1c] loss dengan SDPA 'math' saja (tanpa kernel experimental AMD)")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    print(f"  asli: {loss_of(imgs):.3f}  tertukar: {loss_of(imgs.roll(1, 0)):.3f}  putih: {loss_of(white):.3f}")

    print("\n[2] FP32 vs FP16 (autocast)")
    print(f"  fp32: {loss_of(imgs):.3f}   fp16: {loss_of(imgs, amp=True):.3f}")

    print("\n[3] tebakan (greedy) vs jawaban")
    with torch.no_grad():
        out = model.predict_batch(imgs[:6], beam=1, top_k=1)
    for hyps, ref in zip(out, batch["latex"][:6], strict=True):
        print("  ref :", ref)
        print("  pred:", vocab.decode(hyps[0][0]) if hyps else "")

    out_dir = Path(a.ckpt).parent
    tiles = []
    for im in batch["images"][:6]:
        x = im.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
        tiles.append((np.clip(x, 0, 1) * 255).astype(np.uint8))
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
    path = out_dir / "diag_inputs.png"
    cv2.imwrite(str(path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"\n[4] gambar yang masuk ke model disimpan: {path}")


if __name__ == "__main__":
    main()
