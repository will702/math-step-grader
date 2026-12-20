"""Transformer decoder with greedy and batched beam search."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from mathgrader.data.tokenizer import EOS, PAD, SOS, UNK


def length_norm(score: float, n: int, length_penalty: float = 0.6) -> float:
    """GNMT length normalisation of a summed log-prob over ``n`` tokens (incl. EOS)."""
    return score / (((5 + n) / 6) ** length_penalty)


def sinusoidal(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n).float()[:, None]
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TransformerDecoderLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, layers: int = 3, heads: int = 8,
                 ff: int = 1024, dropout: float = 0.1, max_len: int = 200,
                 tie_embeddings: bool = True):
        super().__init__()
        self.d_model, self.max_len, self.vocab_size = d_model, max_len, vocab_size
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.register_buffer("pe", sinusoidal(max_len + 8, d_model), persistent=False)
        layer = nn.TransformerDecoderLayer(d_model, heads, ff, dropout, batch_first=True,
                                           norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(d_model))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.out.weight = self.embed.weight
        # nn.Embedding starts at N(0, 1); with tied output weights the logits get std ~sqrt(d_model)
        # (loss in the hundreds at step 0). Use std d_model**-0.5 as in "Attention Is All You Need".
        nn.init.normal_(self.embed.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()

    def forward(self, tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        t = tokens.size(1)
        x = self.embed(tokens) * math.sqrt(self.d_model) + self.pe[:t][None].to(memory.dtype)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tokens.device), 1)
        x = self.decoder(self.drop(x), memory, tgt_mask=causal,
                         tgt_key_padding_mask=(tokens == PAD))
        return self.out(x)

    @torch.no_grad()
    def beam_search(self, memory: torch.Tensor, beam: int = 5, max_len: int | None = None,
                    length_penalty: float = 0.6, top_k: int = 3
                    ) -> list[list[tuple[list[int], float]]]:
        """Batched beam search. Returns per sample up to top_k (token ids, sum log-prob),
        sorted by length-normalized score (GNMT penalty)."""
        B, K, V = memory.size(0), max(beam, 1), self.vocab_size
        dev = memory.device
        max_len = min(max_len or self.max_len, self.max_len)
        mem = memory.repeat_interleave(K, 0)
        seqs = torch.full((B * K, 1), SOS, dtype=torch.long, device=dev)
        scores = torch.zeros(B, K, device=dev)
        scores[:, 1:] = float("-inf")
        finished: list[list[tuple[list[int], float, float]]] = [[] for _ in range(B)]

        def norm(score: float, n: int) -> float:
            return length_norm(score, n, length_penalty)

        for step in range(max_len):
            logp = F.log_softmax(self(seqs, mem)[:, -1].float(), -1)
            logp[:, [PAD, SOS, UNK]] = float("-inf")
            if step == max_len - 1:  # force termination
                eos_only = torch.full_like(logp, float("-inf"))
                eos_only[:, EOS] = logp[:, EOS].clamp(min=-1e4)
                logp = eos_only
            cand = (scores.view(B * K, 1) + logp).view(B, K * V)
            n_cand = min(2 * K, K * V)
            top_s, top_i = cand.topk(n_cand, dim=1)
            top_s, top_i = top_s.cpu(), top_i.cpu()
            src, tok, new_scores = [], [], []
            for b in range(B):
                alive = []
                for r in range(n_cand):
                    s = float(top_s[b, r])
                    if s == float("-inf"):
                        break
                    bi, c = int(top_i[b, r]) // V, int(top_i[b, r]) % V
                    if c == EOS:
                        if r < K and len(finished[b]) < K:
                            ids = seqs[b * K + bi, 1:].tolist()
                            finished[b].append((ids, s, norm(s, len(ids) + 1)))
                    else:
                        alive.append((bi, c, s))
                    if len(alive) == K:
                        break
                while len(alive) < K:  # pad (dead beams)
                    alive.append((0, EOS, float("-inf")))
                for bi, c, s in alive:
                    src.append(b * K + bi)
                    tok.append(c)
                    new_scores.append(s)
            seqs = torch.cat([seqs[torch.tensor(src, device=dev)],
                              torch.tensor(tok, device=dev)[:, None]], 1)
            scores = torch.tensor(new_scores, device=dev).view(B, K)
            if all(len(f) >= K for f in finished):
                break
        out = []
        for b in range(B):
            fin = sorted(finished[b], key=lambda x: -x[2])[:top_k]
            out.append([(ids, s) for ids, s, _ in fin])
        return out

    @torch.no_grad()
    def greedy(self, memory: torch.Tensor, max_len: int | None = None) -> list[list[int]]:
        return [r[0][0] if r else [] for r in self.beam_search(memory, 1, max_len, top_k=1)]
