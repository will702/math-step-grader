"""Cek encoder: apakah fitur gambar berbeda antar gambar, di GPU vs CPU, model terlatih vs baru.

    uv run python scripts/diagnose_e1_v3.py --ckpt runs/e1_overfit2/last.pt
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import timm
import torch

from mathgrader.data.dataset import LatexLineDataset, collate_fn
from mathgrader.data.tokenizer import Vocab
from mathgrader.models.im2latex import build_model


def spread(feat: torch.Tensor) -> str:
    f = feat.float().flatten(1)
    return f"std_antar_gambar={f.std(0).mean().item():.6f}  std_dalam_gambar={f.std(1).mean().item():.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/e1_overfit2/last.pt")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg, vocab = ck["config"], Vocab(ck["vocab"])
    files = [p for p in cfg["data"]["train"] if Path(p).exists()]
    ds = LatexLineDataset(files, vocab, cfg, train=False, max_samples=16)
    x = collate_fn([ds[i] for i in range(16)])["images"]
    dev = torch.device("cuda")
    enc_cfg = cfg["model"]["encoder"]
    print("encoder:", enc_cfg)

    model = build_model(cfg, vocab)
    model.load_state_dict(ck["model"])
    bb = model.encoder.backbone.eval()

    def run(m, name):
        for d in ("cuda", "cpu"):
            mm = copy.deepcopy(m).to(d).eval()
            with torch.no_grad():
                f = mm.forward_features(x.to(d))
            print(f"  {name:22s} {d:4s}: {spread(f)}")

    print("\n[A] backbone hasil training (checkpoint)")
    run(bb, "terlatih")
    print("[B] backbone baru, bobot acak")
    run(timm.create_model(enc_cfg["name"], pretrained=False, num_classes=0), "acak")
    print("[C] backbone baru, pretrained")
    try:
        run(timm.create_model(enc_cfg["name"], pretrained=True, num_classes=0), "pretrained")
    except Exception as e:  # noqa: BLE001
        print("  gagal load pretrained:", repr(e)[:200])

    print("\n[D] encoder penuh terlatih -> memori, GPU vs CPU")
    for d in ("cuda", "cpu"):
        mm = copy.deepcopy(model.encoder).to(d).eval()
        with torch.no_grad():
            print(f"  {d:4s}: {spread(mm(x.to(d)))}")

    print("\n[E] pretrained dimuat? ", enc_cfg.get("pretrained"))


if __name__ == "__main__":
    main()
