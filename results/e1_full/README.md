# Initial experiment: e1_full

Model: ConvNeXt-T encoder (pretrained ImageNet) + Transformer decoder.
Data train: HME100K, CROHME, sintetis (sekitar 84 ribu). 10 epoch, batch 16, GPU AMD (ROCm).

## Hasil

Validasi: CER terbaik 0,854 (epoch 3 dan 4), akhir 0,985. ExpRate 0.

| Test | n | CER | ExpRate | Catatan |
|---|---|---|---|---|
| HME100K | 500 | 0,763 | 0,2% | |
| Sintetis | 300 | 0,886 | 0% | |
| CROHME | 500 | 1,160 | 0% | Tidak valid, lihat masalah 2 |

Deteksi baris salah (30 halaman sintetis, dengan model): akurasi baris-salah-pertama 43,3%, F1 baris salah 0.
Angka 43,3% sama dengan proporsi halaman tanpa kesalahan (13 dari 30): tidak ada kesalahan yang terdeteksi.
Pengecek langkah saja, tanpa model (oracle): F1 1,0 pada 30 halaman yang sama.

## Masalah yang ditemukan

1. Prediksi model sama untuk semua 1.300 gambar test (`x = \frac { 1 } { 2 }`). Model belum memanfaatkan isi gambar. Penyebabnya belum diketahui.
2. Gambar CROHME hasil `scripts/download_hf.py` putih di atas hitam dan berukuran 1366x768, tidak sesuai yang diharapkan project.
   Data ini ikut dipakai saat training dan validasi.

## Rencana lanjut

Perbaiki konversi CROHME, cari penyebab kegagalan lewat uji skala kecil, lalu training ulang.

## Isi folder

`config.yaml`, `vocab.json`, `metrics.csv`, `ringkasan.csv`, `*_summary.json`, `*_per_sample.csv` (berisi label asli dataset),
`grading_e1_full.json`, `eval_grading_oracle.json`. Bobot model (`best.pt`, sekitar 125 MB) tidak disimpan di git.
