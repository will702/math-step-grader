"""Self-contained inference wrapper around a trained checkpoint."""

from __future__ import annotations

import copy
import math
import os
import threading

import numpy as np
import torch

from mathgrader.data.dataset import (
    build_preprocess_fn,
    image_spec,
    pad_images,
    resize_for_model,
)
from mathgrader.data.tokenizer import Vocab, detokenize
from mathgrader.models.decoder import length_norm
from mathgrader.models.im2latex import build_model


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def softmax_probs(logps: list[float]) -> list[float]:
    if not logps:
        return []
    m = max(logps)
    ex = [math.exp(x - m) for x in logps]
    z = sum(ex)
    return [e / z for e in ex]


class Recognizer:
    def __init__(self, model: torch.nn.Module, vocab: Vocab, cfg: dict, device: torch.device,
                 batch_size: int = 16):
        self.model, self.vocab, self.cfg, self.device = model.to(device).eval(), vocab, cfg, device
        self.spec = image_spec(cfg)
        self.pre = build_preprocess_fn(cfg)
        self.batch_size = batch_size
        self.beam = 5
        self._lock = threading.Lock()  # the model is shared across API worker threads
        if device.type == "cpu":
            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))

    @classmethod
    def from_checkpoint(cls, path: str, device: str | None = None) -> Recognizer:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = copy.deepcopy(ckpt["config"])
        if cfg["model"]["type"] == "im2latex":
            cfg["model"].setdefault("encoder", {})["pretrained"] = False  # weights come from ckpt
        vocab = Vocab(ckpt["vocab"])
        model = build_model(cfg, vocab)
        model.load_state_dict(ckpt["model"])
        return cls(model, vocab, cfg, pick_device(device))

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _ranking_score(self, logp: float, n_tokens: int) -> float:
        """Score used to order beams: GNMT length-normalised for the seq2seq decoder."""
        if self.cfg.get("model", {}).get("type") == "crnn_ctc":
            return logp
        return length_norm(logp, n_tokens + 1)

    def predict(self, images: list[np.ndarray], top_k: int = 3, beam: int | None = None
                ) -> list[list[tuple[str, float]]]:
        """Thread-safe wrapper around :meth:`_predict`."""
        with self._lock:
            return self._predict(images, top_k, beam)

    @torch.no_grad()
    def _predict(self, images: list[np.ndarray], top_k: int = 3, beam: int | None = None
                ) -> list[list[tuple[str, float]]]:
        """images: list of gray uint8 HxW. Returns per image up to top_k (latex, prob),
        probabilities (softmax of the beam ranking scores) over the returned beams, in beam
        order (best first); text is detokenized for the grader."""
        beam = beam or max(self.beam, top_k)
        results: list[list[tuple[str, float]]] = []
        for i in range(0, len(images), self.batch_size):
            chunk = images[i : i + self.batch_size]
            arrs = []
            for im in chunk:
                if im.ndim == 3:
                    im = im.mean(-1).astype(np.uint8)
                arrs.append(torch.from_numpy(resize_for_model(self.pre(im), self.spec)))
            x, widths = pad_images(arrs)
            out = self.model.predict_batch(x.to(self.device), widths, beam=beam, top_k=top_k)
            for hyps in out:
                probs = softmax_probs([self._ranking_score(lp, len(ids)) for ids, lp in hyps])
                results.append([(detokenize(self.vocab.decode(ids)), p)
                                for (ids, _), p in zip(hyps, probs, strict=True)])
        return results
