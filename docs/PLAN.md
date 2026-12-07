# Plan

Phase-by-phase. Each phase ends with a stop for approval. Hour figures are my **estimates**, not measurements, and assume Kaggle free GPUs whose session limits cut training into resumable chunks. Time budget: about 15 hours a week, which leaves room for the optional tracking phase.

| Phase | Deliverable | Done when | Est. hours |
|---|---|---|---|
| 0 Scope & licensing | LICENSING.md, DECISIONS.md D-001..D-007, this plan | You approve | 2–3 |
| 1 Baseline | `scripts/download.py`, `convert_visdrone.py` (VisDrone → YOLO txt), `dataset_stats.py` (class counts, box-size histograms, small/medium/large share); nano model fine-tuned; mAP50, mAP50-95, per-class AP on val | Numbers come from a committed script and a saved run | 10–15 |
| 2 Small objects | Same model at several input sizes (e.g. 640 / 960 / 1280) vs SAHI sliced inference at 640; table of mAP (overall and small-object AP) vs latency per option | Every row has a measured latency on a named device | 8–12 |
| 3 Export & quantization | ONNX and TFLite/LiteRT; FP32 vs FP16 vs INT8 (calibrated on a train subset); table of mAP, file size, latency | INT8 accuracy drop is measured, not assumed | 6–10 |
| 4 On-device demo | Raspberry Pi 5 Python script (ONNX Runtime / LiteRT, CPU); boxes + FPS overlay on a VisDrone sequence or camera; benchmark table (FPS, latency/frame, memory) | Recorded on the real device | 12–20 |
| 5 Tracking (optional) | ByteTrack on VisDrone-MOT val; MOTA, IDF1, HOTA via TrackEval | Metrics from TrackEval output | 8–12 |
| 6 Engineering quality | pytest (converter, stats, box math), GitHub Actions CI (lint + tests on CPU, no GPU), pinned `requirements.txt`/lockfile, MODEL_CARD.md, README with pitch, tables, GIF placeholder, reproduce steps | CI green on main | 6–10 |

Tests and CI start small in Phase 1 (converter tests) and grow; Phase 6 finishes them rather than adding them all at the end.

## Repository layout (target)
```
configs/        dataset yaml, training and benchmark configs
scripts/        download, convert, stats, train, eval, export, bench
src/uavperc/    importable code: conversion, metrics helpers, tiling
tests/
notebooks/      thin Colab/Kaggle launchers that call scripts/
results/        metrics JSON/CSV and plots committed; no weights, no data
pi/            Phase 4 (Raspberry Pi 5)
docs/
```

## Risks
- **Free GPU limits** interrupt training: resume from checkpoints, keep runs short, save to Drive/Kaggle output.
- **High-res + tiling is slow on device:** Phase 2 may show the best accuracy option misses the latency budget. That is a valid result and gets reported.
- **INT8 hurts small objects most:** measured per size bucket in Phase 3.
- **Evaluator mismatch** with the official MATLAB toolkit: see D-005.
