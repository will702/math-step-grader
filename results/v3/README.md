# Results (10 epochs, seed 0, same data split)

- `summary.csv`: validation (best epoch) and test results (beam 5) for Baseline, E1-E4.
- `runs/<run>/metrics.csv` and `config.yaml`: per-epoch metrics and the config of each run (checkpoints are not in git).
- `fig_*.png`: training curves. `Group17_Final_Project_Progress_v3.*`: the report.

Runs: baseline_full2 (CRNN+CTC), e1_full2 (ConvNeXt-T), e2_full (no augmentation), e3_full (encoder from scratch), e4_full (Swin-T).

Caveats: one seed; Baseline/E1 and E2-E4 were trained on different PyTorch/ROCm installs (E2-E4: 2.11.0 + ROCm 7.13.0); E1 vs E4 differ in pretraining data; E3 uses encoder lr 3e-4; the 30-page grading test was not repeated with the new models.
