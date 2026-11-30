"""Ambil HME100K / CROHME dari Hugging Face, langsung jadi format labels.jsonl project.

Pengganti Langkah 4b dan 4c. Jalankan dari root project:

    uv run --with datasets python scripts/download_hf.py crohme
    uv run --with datasets python scripts/download_hf.py hme100k

Sumbernya upload pihak ketiga (bukan rilis resmi) dan tidak mencantumkan lisensi.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

from PIL import Image

REPOS = {"hme100k": "ConstantHao/HME100K", "crohme": "Neeze/CROHME-full"}


def pick(columns: list[str], names: tuple[str, ...]) -> str:
    lower = {c.lower(): c for c in columns}
    for n in names:
        if n in lower:
            return lower[n]
    raise SystemExit(f"kolom {names} tidak ada; kolom yang tersedia: {columns}")


def to_gray(value) -> Image.Image:
    if isinstance(value, dict):  # {"bytes": ..., "path": ...}
        value = Image.open(io.BytesIO(value["bytes"]))
    if value.mode in ("RGBA", "LA", "P"):  # latar transparan -> putih
        value = value.convert("RGBA")
        value = Image.alpha_composite(Image.new("RGBA", value.size, "white"), value)
    return value.convert("L")


def write(parts, out: Path) -> int:
    """parts: list of (dataset, indices)."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    n = 0
    with (out / "labels.jsonl").open("w", encoding="utf-8") as f:
        for ds, indices in parts:
            img_col = pick(ds.column_names, ("image",))
            txt_col = pick(ds.column_names, ("latex", "label", "text"))
            for i in indices:
                row = ds[i]
                latex = str(row[txt_col]).strip()
                if not latex:
                    continue
                name = f"{n:06d}.png"
                to_gray(row[img_col]).save(out / "images" / name)
                rec = {"image": f"images/{name}", "latex": latex}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
    print(f"{out}: {n} gambar")
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=sorted(REPOS))
    ap.add_argument("--out", default=None, help="default data/<dataset>")
    a = ap.parse_args()

    from datasets import load_dataset

    data = load_dataset(REPOS[a.dataset])
    print({k: len(v) for k, v in data.items()})
    out = Path(a.out or f"data/{a.dataset}")

    if a.dataset == "hme100k":  # val = 2% dari train, seperti konverter project
        train = data["train"]
        idx = list(range(len(train)))
        random.Random(0).shuffle(idx)
        n_val = int(len(idx) * 0.02)
        write([(train, idx[:n_val])], out / "val")
        write([(train, idx[n_val:])], out / "train")
        write([(data["test"], range(len(data["test"])))], out / "test")
    else:  # seperti default project: val = 2014, test = 2016 + 2019
        write([(data["train"], range(len(data["train"])))], out / "train")
        write([(data["2014"], range(len(data["2014"])))], out / "val")
        write([(data[k], range(len(data[k]))) for k in ("2016", "2019")], out / "test")


if __name__ == "__main__":
    main()
