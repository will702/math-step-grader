"""Baseline CRNN + CTC. Blank index == PAD index == 0."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mathgrader.data.tokenizer import PAD

BLANK = PAD
NEG_INF = float("-inf")


def _lse(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def greedy_decode(logp: np.ndarray) -> tuple[list[int], float]:
    """logp: (T, V) log-probs -> (ids, path log-prob)."""
    best = logp.argmax(-1)
    score = float(logp[np.arange(len(best)), best].sum())
    out, prev = [], -1
    for c in best:
        if c != prev and c != BLANK:
            out.append(int(c))
        prev = c
    return out, score


def prefix_beam_search(logp: np.ndarray, beam: int = 5, prune: int = 12,
                       top_k: int = 3) -> list[tuple[list[int], float]]:
    """CTC prefix beam search. Returns top_k (ids, log-prob of prefix) sorted desc."""
    beams: dict[tuple, tuple[float, float]] = {(): (0.0, NEG_INF)}  # prefix -> (p_blank, p_nonblank)
    for t in range(logp.shape[0]):
        lp = logp[t]
        cand = np.argsort(-lp)[:prune]
        nxt: dict[tuple, list[float]] = {}

        for prefix, (pb, pnb) in beams.items():
            ptot = _lse(pb, pnb)
            e = nxt.setdefault(prefix, [NEG_INF, NEG_INF])
            e[0] = _lse(e[0], ptot + float(lp[BLANK]))
            last = prefix[-1] if prefix else None
            for c in cand:
                c = int(c)
                if c == BLANK:
                    continue
                p = float(lp[c])
                newp = prefix + (c,)
                if c == last:
                    n = nxt.setdefault(newp, [NEG_INF, NEG_INF])
                    n[1] = _lse(n[1], pb + p)
                    e = nxt.setdefault(prefix, [NEG_INF, NEG_INF])
                    e[1] = _lse(e[1], pnb + p)
                else:
                    n = nxt.setdefault(newp, [NEG_INF, NEG_INF])
                    n[1] = _lse(n[1], ptot + p)
        ranked = sorted(nxt.items(), key=lambda kv: -_lse(*kv[1]))[:beam]
        beams = {k: (v[0], v[1]) for k, v in ranked}
    ranked = sorted(beams.items(), key=lambda kv: -_lse(*kv[1]))[:top_k]
    return [(list(k), _lse(*v)) for k, v in ranked]


def _block(cin, cout):
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True)]


class CRNN(nn.Module):
    """VGG-style CNN (6 conv blocks) -> height collapse -> 2-layer BiLSTM -> linear."""

    width_stride = 4

    def __init__(self, vocab_size: int, channels=(64, 128, 256, 256, 512, 512), hidden: int = 256,
                 lstm_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        c = list(channels)
        layers: list[nn.Module] = []
        pools = [(2, 2), (2, 2), (2, 1), (2, 1), (2, 1), None]
        cin = 1
        for cout, pool in zip(c, pools, strict=True):
            layers += _block(cin, cout)
            if pool:
                layers.append(nn.MaxPool2d(pool))
            cin = cout
        self.cnn = nn.Sequential(*layers)
        self.proj = nn.Linear(c[-1], hidden)
        self.rnn = nn.LSTM(hidden, hidden, num_layers=lstm_layers, bidirectional=True,
                           batch_first=True, dropout=dropout if lstm_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, images: torch.Tensor, widths: torch.Tensor | None = None):
        f = self.cnn(images)  # B,C,H',W'
        f = f.mean(2).transpose(1, 2)  # B,T,C
        f, _ = self.rnn(self.drop(self.proj(f)))
        logits = self.out(self.drop(f))  # B,T,V
        if widths is None:
            lens = torch.full((images.size(0),), logits.size(1), dtype=torch.long)
        else:
            lens = (widths // self.width_stride).clamp(1, logits.size(1)).cpu()
        return logits, lens

    def compute_loss(self, batch: dict, label_smoothing: float = 0.0) -> torch.Tensor:
        logits, lens = self(batch["images"], batch["widths"])
        logp = F.log_softmax(logits.float(), -1).transpose(0, 1)  # T,B,V
        if logp.device.type != "cuda":  # CTC kernels are unreliable off-CUDA (e.g. MPS)
            logp = logp.cpu()
        return F.ctc_loss(logp, batch["ids"].cpu(), lens, batch["lengths"].cpu(), blank=BLANK,
                          zero_infinity=True)

    @torch.no_grad()
    def predict_batch(self, images, widths=None, beam: int = 1, top_k: int = 1, max_len=None):
        self.eval()
        logits, lens = self(images, widths)
        logp = F.log_softmax(logits.float(), -1).cpu().numpy()
        res = []
        for b in range(logp.shape[0]):
            lp = logp[b, : int(lens[b])]
            if beam <= 1:
                res.append([greedy_decode(lp)])
            else:
                res.append(prefix_beam_search(lp, beam=beam, top_k=top_k))
        return res
