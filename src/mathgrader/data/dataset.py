"""Line-level OCR dataset (labels.jsonl format) for CRNN and encoder-decoder models."""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from mathgrader.data.tokenizer import EOS, PAD, Vocab, normalize, tokenize

log = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CRNN_WIDTH_STRIDE = 4  # total horizontal downsampling of the CRNN CNN

Gray = np.ndarray
ImgFn = Callable[[Gray], Gray]


_WARNED: set[str] = set()


def _identity(x: Gray) -> Gray:
    return x


def _lazy_builder(name: str, cfg: dict) -> ImgFn:
    try:
        from mathgrader.preprocess import augment

        return getattr(augment, name)(cfg)
    except Exception as e:  # noqa: BLE001  module missing / not ready yet
        if name not in _WARNED:
            _WARNED.add(name)
            log.warning("mathgrader.preprocess.augment.%s unavailable (%s); using identity",
                        name, e)
        return _identity


def build_preprocess_fn(cfg: dict) -> ImgFn:
    return _lazy_builder("build_preprocess", cfg)


def build_train_aug_fn(cfg: dict) -> ImgFn:
    return _lazy_builder("build_train_aug", cfg)


def image_spec(cfg: dict) -> dict:
    """Resolve image sizing parameters from a full config."""
    m = cfg.get("model", {})
    if m.get("type", "im2latex") == "crnn_ctc":
        c = m.get("crnn", {})
        return {"kind": "crnn", "height": int(c.get("img_height", 64)),
                "max_width": int(c.get("max_width", 768))}
    return {"kind": "seq", "size": int(m.get("encoder", {}).get("img_size", 224))}


def read_gray(path: str | Path) -> Gray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def resize_for_model(gray: Gray, spec: dict) -> np.ndarray:
    """gray uint8 HxW -> float32 CxHxW tensor-ready array (white background padding)."""
    h, w = gray.shape[:2]
    if spec["kind"] == "crnn":
        H = spec["height"]
        new_w = max(CRNN_WIDTH_STRIDE * 2, min(spec["max_width"], round(w * H / max(h, 1))))
        new_w = int(np.ceil(new_w / CRNN_WIDTH_STRIDE) * CRNN_WIDTH_STRIDE)
        img = cv2.resize(gray, (new_w, H), interpolation=cv2.INTER_AREA)
        x = img.astype(np.float32) / 255.0
        return ((x - 0.5) / 0.5)[None]
    S = spec["size"]
    scale = S / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    img = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((S, S), 255, dtype=np.uint8)
    y0, x0 = (S - nh) // 2, 0
    canvas[y0 : y0 + nh, x0 : x0 + nw] = img
    x = canvas.astype(np.float32) / 255.0
    x = np.repeat(x[..., None], 3, axis=2)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1)


def read_jsonl(paths: list[str]) -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for p in paths:
        p = Path(p)
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                items.append((p.parent / rec["image"], rec["latex"]))
    return items


class LatexLineDataset(Dataset):
    def __init__(self, jsonl_paths: list[str], vocab: Vocab, cfg: dict, train: bool = False,
                 max_samples: int | None = None, max_len: int | None = None, seed: int = 0):
        self.vocab = vocab
        self.cfg = cfg
        self.train = train
        self.spec = image_spec(cfg)
        self.ctc = cfg.get("model", {}).get("type") == "crnn_ctc"
        self.pre = build_preprocess_fn(cfg)
        self.aug = build_train_aug_fn(cfg) if train else _identity
        self.items = read_jsonl(jsonl_paths)
        if max_len is None:
            max_len = int(cfg.get("model", {}).get("decoder", {}).get("max_len", 200))
        self.max_len = max_len
        if max_samples is not None and len(self.items) > max_samples:
            rng = random.Random(seed)
            self.items = rng.sample(self.items, max_samples)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        path, latex = self.items[idx]
        gray = read_gray(path)
        gray = self.aug(gray)  # photometric/geometric augmentation on the raw image first,
        gray = self.pre(gray)  # then the deterministic preprocessing (deskew/binarize)
        img = resize_for_model(gray, self.spec)
        norm = normalize(latex)
        ids = self.vocab.encode(tokenize(norm), add_special=not self.ctc)
        if not self.ctc and len(ids) > self.max_len:
            ids = ids[: self.max_len - 1] + [EOS]
        return {"image": torch.from_numpy(np.ascontiguousarray(img)),
                "ids": torch.tensor(ids, dtype=torch.long), "latex": norm}


def pad_images(images: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad CxHxW tensors to max width with 'white' (value of a white pixel after norm)."""
    widths = torch.tensor([im.shape[-1] for im in images])
    W = int(widths.max())
    C, H = images[0].shape[0], images[0].shape[1]
    out = torch.empty(len(images), C, H, W)
    for i, im in enumerate(images):
        white = im.new_tensor(_white_value(C)).view(C, 1, 1)
        out[i] = white.expand(C, H, W)
        out[i, :, :, : im.shape[-1]] = im
    return out, widths


def _white_value(channels: int) -> list[float]:
    if channels == 1:
        return [1.0]
    return list((1.0 - IMAGENET_MEAN) / IMAGENET_STD)


def collate_fn(batch: list[dict]) -> dict:
    images, widths = pad_images([b["image"] for b in batch])
    lengths = torch.tensor([len(b["ids"]) for b in batch])
    ids = torch.full((len(batch), int(lengths.max())), PAD, dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, : len(b["ids"])] = b["ids"]
    return {"images": images, "widths": widths, "ids": ids, "lengths": lengths,
            "mask": ids != PAD, "latex": [b["latex"] for b in batch]}

