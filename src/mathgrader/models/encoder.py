"""timm image encoder -> flattened feature sequence with 2D sinusoidal positional encoding."""

from __future__ import annotations

import math

import timm
import torch
from torch import nn


def pos_encoding_2d(h: int, w: int, d: int, device=None) -> torch.Tensor:
    """(h*w, d) 2D sinusoidal encoding; first d/2 dims encode y, rest x."""
    assert d % 4 == 0, "d_model must be divisible by 4"
    dh = d // 2

    def enc(n: int, dim: int) -> torch.Tensor:
        pos = torch.arange(n, device=device).float()[:, None]
        div = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
        pe = torch.zeros(n, dim, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    ye, xe = enc(h, dh), enc(w, dh)
    pe = torch.cat([ye[:, None, :].expand(h, w, dh), xe[None, :, :].expand(h, w, dh)], -1)
    return pe.reshape(h * w, d)


def create_backbone(name: str, img_size: int, pretrained: bool, drop_path: float = 0.0):
    kwargs: dict = {"pretrained": pretrained, "num_classes": 0}
    if drop_path:
        kwargs["drop_path_rate"] = drop_path
    if name.startswith("swin"):
        kwargs["img_size"] = img_size
        # largest window that tiles every stage: final stage grid is img_size // 32
        kwargs["window_size"] = max(img_size // 32, 1)
    return timm.create_model(name, **kwargs)


class ImageEncoder(nn.Module):
    def __init__(self, name: str = "convnext_tiny", img_size: int = 224, pretrained: bool = False,
                 d_model: int = 256, drop_path: float = 0.0):
        super().__init__()
        self.name, self.img_size = name, img_size
        self.backbone = create_backbone(name, img_size, pretrained, drop_path)
        self.num_features = self.backbone.num_features
        self.proj = nn.Linear(self.num_features, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone.forward_features(x)
        if f.ndim == 4:
            # swin (timm >= 0.9) returns NHWC, convnext returns NCHW
            if f.shape[-1] == self.num_features and f.shape[1] != self.num_features:
                pass  # NHWC
            else:
                f = f.permute(0, 2, 3, 1)
            b, h, w, c = f.shape
            f = f.reshape(b, h * w, c)
        else:  # B,N,C tokens (e.g. ViT); assume square grid
            b, n, c = f.shape
            h = w = math.isqrt(n)
            f = f[:, : h * w]
        f = self.norm(self.proj(f))
        return f + pos_encoding_2d(h, w, self.d_model, f.device).to(f.dtype)[None]
