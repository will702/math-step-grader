"""Encoder-decoder model (timm encoder + Transformer decoder) and the model factory."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mathgrader.data.tokenizer import PAD, Vocab
from mathgrader.models.crnn_ctc import CRNN
from mathgrader.models.decoder import TransformerDecoderLM
from mathgrader.models.encoder import ImageEncoder


class Im2Latex(nn.Module):
    def __init__(self, vocab_size: int, encoder_cfg: dict, decoder_cfg: dict):
        super().__init__()
        d_model = int(decoder_cfg.get("d_model", 256))
        self.encoder = ImageEncoder(
            name=encoder_cfg.get("name", "convnext_tiny"),
            img_size=int(encoder_cfg.get("img_size", 224)),
            pretrained=bool(encoder_cfg.get("pretrained", False)),
            d_model=d_model,
            drop_path=float(encoder_cfg.get("drop_path", 0.0)),
        )
        self.decoder = TransformerDecoderLM(
            vocab_size, d_model=d_model, layers=int(decoder_cfg.get("layers", 3)),
            heads=int(decoder_cfg.get("heads", 8)), ff=int(decoder_cfg.get("ff", 1024)),
            dropout=float(decoder_cfg.get("dropout", 0.1)),
            max_len=int(decoder_cfg.get("max_len", 200)),
            tie_embeddings=bool(decoder_cfg.get("tie_embeddings", True)))

    def forward(self, images: torch.Tensor, tokens_in: torch.Tensor) -> torch.Tensor:
        return self.decoder(tokens_in, self.encoder(images))

    def compute_loss(self, batch: dict, label_smoothing: float = 0.0) -> torch.Tensor:
        ids = batch["ids"]
        logits = self(batch["images"], ids[:, :-1])
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), ids[:, 1:].reshape(-1),
                               ignore_index=PAD, label_smoothing=label_smoothing)

    @torch.no_grad()
    def predict_batch(self, images, widths=None, beam: int = 5, top_k: int = 3, max_len=None):
        self.eval()
        return self.decoder.beam_search(self.encoder(images), beam=max(beam, top_k, 1),
                                        max_len=max_len, top_k=top_k)


def build_model(cfg: dict, vocab: Vocab) -> nn.Module:
    m = cfg["model"]
    typ = m["type"]
    if typ == "crnn_ctc":
        c = m.get("crnn", {})
        return CRNN(len(vocab), channels=tuple(c.get("channels", (64, 128, 256, 256, 512, 512))),
                    hidden=int(c.get("hidden", 256)), lstm_layers=int(c.get("layers", 2)),
                    dropout=float(c.get("dropout", 0.1)))
    if typ == "im2latex":
        return Im2Latex(len(vocab), m.get("encoder", {}), m.get("decoder", {}))
    raise ValueError(f"unknown model type {typ!r}")
