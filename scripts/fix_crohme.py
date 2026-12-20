"""Perbaiki gambar CROHME hasil download_hf.py: putih-di-atas-hitam -> hitam-di-atas-putih, crop ke tulisan.

Dipakai SETELAH download_hf.py crohme. Tidak mengubah data/crohme; hasil ditulis ke folder baru:

    uv run python scripts/fix_crohme.py --src data/crohme --out data/crohme_fixed

Lalu cek beberapa gambar dengan mata sebelum dipakai.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

PAD_FRAC = 0.12  # margin di sekeliling tulisan, relatif ke sisi terpanjang
PAD_MIN = 8
MAX_SIDE = 640  # gambar asli 1366x768, terlalu besar untuk dipakai apa adanya


def fix(img: Image.Image) -> Image.Image:
    a = np.asarray(img.convert("L"), dtype=np.uint8)
    if a.mean() < 127:  # latar gelap -> balik supaya tulisan hitam di latar putih
        a = 255 - a
    ink = a < 128
    if not ink.any():
        raise ValueError("gambar kosong")
    ys, xs = np.where(ink)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = max(PAD_MIN, int(PAD_FRAC * max(x1 - x0, y1 - y0)))
    box = (max(0, x0 - pad), max(0, y0 - pad), min(a.shape[1], x1 + pad), min(a.shape[0], y1 + pad))
    out = Image.fromarray(a).crop(box)
    if max(out.size) > MAX_SIDE:
        s = MAX_SIDE / max(out.size)
        out = out.resize((max(1, round(out.width * s)), max(1, round(out.height * s))), Image.LANCZOS)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="data/crohme")
    ap.add_argument("--out", default="data/crohme_fixed")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    total = skipped = 0
    for split in ("train", "val", "test"):
        lab = src / split / "labels.jsonl"
        if not lab.exists():
            print(f"lewati {split}: tidak ada labels.jsonl")
            continue
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        kept = []
        for line in lab.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            try:
                fix(Image.open(src / split / rec["image"])).save(out / split / rec["image"])
            except (ValueError, OSError) as e:
                skipped += 1
                print(f"dilewati {split}/{rec['image']}: {e}")
                continue
            kept.append(line)
            total += 1
        (out / split / "labels.jsonl").write_text("\n".join(kept) + "\n", encoding="utf-8")
        print(f"{split}: {len(kept)} gambar")
    print(f"selesai: {total} gambar, dilewati {skipped} -> {out}")


if __name__ == "__main__":
    main()
