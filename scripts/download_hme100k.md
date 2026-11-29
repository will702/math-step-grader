# Mengunduh HME100K (manual)

HME100K (74.502 train + 24.607 test gambar tulisan tangan) dirilis oleh TAL Education Group
bersama paper *"When Counting Meets HMER: Counting-Aware Network for Handwritten Mathematical
Expression Recognition"* (CAN, ECCV 2022) dan *SAN* (CVPR 2022).

1. Buka repo resmi (SAN / CAN) dan ikuti tautan unduhan dataset di README-nya:
   - https://github.com/tal-tech/SAN
   - https://github.com/LBH1024/CAN
   - atau halaman TAL: https://ai.100tal.com/dataset  (butuh registrasi)
2. Ekstrak sehingga strukturnya menjadi:

```
data/raw/hme100k/
  train/images/*.jpg     train/caption.txt    # baris: <nama_file>\t<token latex dipisah spasi>
  test/images/*.jpg      test/caption.txt
```

3. Konversi ke format baris umum (`labels.jsonl`) dan sisihkan val dari train:

```bash
uv run python -m mathgrader.data.hme100k --src data/raw/hme100k --out data/hme100k
# opsional: --symlink (hemat disk), --val-frac 0.02, --max-samples 2000 (uji cepat)
```

Hasil: `data/hme100k/{train,val,test}/labels.jsonl` + `images/`.
Catatan: lisensi dataset hanya untuk riset/akademik; jangan didistribusikan ulang.
