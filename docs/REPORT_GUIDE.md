# Panduan Laporan: Eksperimen dan Pemetaan LO

## 1. Pemetaan LO ke eksperimen

| LO | Fokus | Eksperimen | Config |
|----|-------|-----------|--------|
| LO-1 | Baseline model pengenalan (CNN + sekuens) | Baseline CRNN+CTC | `baseline_crnn.yaml` |
| LO-2 | Arsitektur encoder-decoder (Swin vs ConvNeXt + Transformer decoder) | E1 | `e1_swin_tfdec.yaml`, `e1_convnext_tfdec.yaml` |
| LO-3 | Pengaruh preprocessing dan augmentasi terhadap CER | E2 | `e2_none`, `e2_thresh_deskew`, `e2_elastic_light`, `e2_all` |
| LO-4 | Transfer learning vs scratch x resolusi 224/384, trade-off | E3 | `e3_{scratch,pretrained}_{224,384}.yaml` |

E2 memakai arsitektur terbaik E1 (default ConvNeXt-T); hanya blok `preprocess`/`augment` yang berbeda.
Jika Swin menang di E1, ubah `model.encoder.name` di `configs/base.yaml` sebelum menjalankan E2/E3.

## 2. Metrik

- **CER** (token): jarak edit token / panjang referensi (korpus). Juga `cer_char`.
- **ExpRate**: persentase ekspresi persis benar; juga <=1 dan <=2 kesalahan token.
- **BLEU-4**: sacrebleu pada token LaTeX ternormalisasi.
- **Latensi** per sampel (ms), **parameter** (M), **VRAM puncak** (MB, hanya CUDA).
- **Akurasi deteksi baris salah**: seberapa sering baris salah pertama ditemukan dengan benar,
  `uv run python -m mathgrader.eval_grading ...` (lihat `--help`).

## 3. Cara mereproduksi

```bash
# Baseline + E1 + E2 + E3 sekaligus
bash scripts/run_experiments.sh
# satu eksperimen
uv run python -m mathgrader.train --config configs/e2_all.yaml
uv run python -m mathgrader.evaluate --ckpt runs/e2_all/best.pt --data data/crohme/test/labels.jsonl
```

| Bagian | Perintah |
|--------|----------|
| Baseline | `train --config configs/baseline_crnn.yaml` |
| E1 | dua config `e1_*` pada data yang sama |
| E2 | empat config `e2_*`; bandingkan CER vs konfigurasi |
| E3 | empat config `e3_*`; catat juga latensi/VRAM |
| Tabel & grafik | `notebooks/analysis.ipynb` |

Gunakan seed tetap (`seed` di config) dan laporkan hasil pada test set yang sama (HME100K test,
CROHME 2016/2019, serta foto sendiri `data/custom_lines`).

## 4. Template tabel trade-off

| Model | CER | ExpRate | BLEU-4 | Latensi (ms) | Parameter (M) | VRAM (MB) | Catatan |
|-------|-----|---------|--------|--------------|---------------|-----------|---------|
| Baseline CRNN | | | | | | | |
| E1 Swin-T + TF dec | | | | | | | |
| E1 ConvNeXt-T + TF dec | | | | | | | |
| E3 scratch 224 | | | | | | | |
| E3 pretrained 224 | | | | | | | |
| E3 scratch 384 | | | | | | | |
| E3 pretrained 384 | | | | | | | |

Diskusi: apakah kenaikan akurasi sebanding dengan kenaikan latensi/memori? Pada resolusi apa
hasilnya mulai jenuh? Model mana yang layak untuk deployment (API CPU)?

## 5. Template analisis kesalahan (simbol mirip)

`summary.json` memuat `top_confusions` dan `similar_symbols`. Isi tabel berikut per model:

| Pasangan (ref <-> pred) | Jumlah | Penyebab dugaan | Contoh gambar | Mitigasi |
|--------------------------|--------|-----------------|---------------|----------|
| `\alpha` <-> `a` | | | | |
| `2` <-> `z` | | | | |
| `1` <-> `l` | | | | |
| `x` <-> `\times` | | | | |
| `0` <-> `o` | | | | |
| `5` <-> `s` | | | | |
| `9` <-> `g` | | | | |
| `\beta` <-> `B` | | | | |
| `-` <-> `_` | | | | |

Langkah: (1) urutkan `per_sample.csv` menurut `token_errors`; (2) tampilkan 5 contoh terburuk;
(3) hubungkan dengan konteks (simbol dalam pangkat/pecahan sering tertukar); (4) usulkan mitigasi
(augmentasi, data tambahan, koreksi berbasis konteks di modul grading).
