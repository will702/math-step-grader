# Math Step Grader

Pengoreksi langkah demi langkah untuk soal matematika tulisan tangan (persiapan olimpiade SMP/SMA).
Sistem membaca foto jawaban, mengubah tiap baris menjadi LaTeX, lalu memeriksa ekuivalensi
antar-langkah secara simbolik untuk menemukan **baris pertama yang salah**.

## Arsitektur

```mermaid
flowchart LR
  A[Foto jawaban] --> B[Preprocess: threshold, deskew, segmentasi baris]
  B --> C[Recognizer: gambar baris -> LaTeX top-k]
  C --> D[Parser LaTeX -> SymPy]
  D --> E[Cek ekuivalensi langkah i vs i+1]
  E --> F[Baris salah pertama + koreksi]
  F --> G[API FastAPI] --> H[Web UI]
```

```
 gambar baris --> [CNN/Swin/ConvNeXt encoder] --> [BiLSTM+CTC | Transformer decoder] --> LaTeX
```

Model pengenal (`src/mathgrader/models/`): baseline CRNN+CTC, serta encoder-decoder
(Swin-T atau ConvNeXt-T + Transformer decoder, beam search).

## Setup

```bash
uv sync                      # Python 3.11, semua dependensi
uv run pytest                # tes
uv run ruff check src tests
```

## Persiapan data

Semua sumber memakai format baris yang sama: `labels.jsonl` per split, tiap baris
`{"image": "<path relatif>", "latex": "..."}`.

```bash
# HME100K (manual, lihat scripts/download_hme100k.md)
uv run python -m mathgrader.data.hme100k --src data/raw/hme100k --out data/hme100k
# CROHME (InkML -> PNG)
bash scripts/download_crohme.sh
uv run python -m mathgrader.data.crohme --src data/raw/crohme --out data/crohme
# Data sintetis langkah-langkah aljabar
uv run python scripts/make_synth.py
# Foto sendiri (opsional): data/custom/labels.jsonl -> potong per baris
uv run python -m mathgrader.data.custom --src data/custom --out data/custom_lines
```

## Training

Uji cepat lokal (otomatis membuat data mathtext kecil bila data belum ada, < 1 menit):

```bash
uv run python -m mathgrader.train --config configs/baseline_crnn.yaml --smoke
uv run python -m mathgrader.train --config configs/e1_convnext_tfdec.yaml --smoke
```

Training sebenarnya di Colab/Kaggle GPU: buka `notebooks/colab_train.ipynb`, atau

```bash
uv run python -m mathgrader.train --config configs/e1_convnext_tfdec.yaml \
    --override training.epochs=10 training.batch_size=32
bash scripts/run_experiments.sh          # seluruh eksperimen + evaluasi
```

Config memakai `inherit: base.yaml` (deep-merge). Checkpoint (`best.pt`, `last.pt`) berisi
config + vocab sehingga mandiri; `runs/<nama>/metrics.csv` mencatat kurva belajar.

## Evaluasi

```bash
uv run python -m mathgrader.evaluate --ckpt runs/e1_convnext_tfdec/best.pt \
    --data data/hme100k/test/labels.jsonl --beam 5
# -> outputs/<run>__<dataset>/{summary.json, per_sample.csv}
uv run python -m mathgrader.eval_grading ...   # akurasi deteksi baris salah
```

Metrik: CER, ExpRate (exact, <=1, <=2 kesalahan token), BLEU-4, latensi, analisis simbol mirip.
Analisis perbandingan: `notebooks/analysis.ipynb`. Panduan laporan: `docs/REPORT_GUIDE.md`.

## Menjalankan API dan Web

```bash
uv run uvicorn api.main:app --reload
cd web && npm install && npm run dev
```

Tanpa checkpoint terlatih, API dapat memakai `checkpoints/smoke_im2latex.pt` (model tak terlatih,
hanya untuk uji alur).

## Struktur

```
src/mathgrader/{data,preprocess,models,grading}/   train.py  evaluate.py
configs/  scripts/  notebooks/  docs/  tests/  api/  web/
```
