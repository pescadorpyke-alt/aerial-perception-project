# Run log

Every training run, including the ones that failed or whose numbers are not used. Numbers in the README come only from runs marked **reported**, and only from the files those runs saved.

## Run 1 · Phase 1 baseline · 2026-12-07 · not reported (artifacts lost)
- **Code:** commit `879a391`, `configs/baseline.yaml` (YOLO26n, 640, batch 16, seed 0, patience 20).
- **Hardware:** Kaggle, Tesla T4 (one of two GPUs used). Ultralytics 8.4.230, torch 2.11.0+cu130, Python 3.13.16 (from the training log).
- **What happened:** Early stopping ended training at epoch 87; the best checkpoint was epoch 67; 87 epochs took 2.225 h. The run used an interactive Kaggle draft session with no persistence. When the session ended, `/kaggle/working` (weights, metrics JSON, plots) was deleted before anything was downloaded.
- **Why its numbers are not reported:**
  1. Evaluation ran code from before the `max_det` fix (D-010), so the val metrics were computed with at most 300 detections per image on a split with up to 317 objects per image.
  2. The saved files are gone, so the numbers cannot be traced to an artifact in the repo (D-005).
- **What it was still useful for:** it showed the pipeline runs end to end on the full dataset, that an epoch takes roughly 1.5 minutes on one T4, and that early stopping ends the run well inside one Kaggle session.
- **Process fix:** the notebook now tells you to run with Save Version → Save & Run All, which keeps the output, and it deletes the re-downloadable dataset at the end so the saved output stays small.

## Run 2, attempt 1 · 2026-12-07 · cancelled after 2 minutes
- Committed Kaggle run (Version 1 of the notebook). Google Drive refused the train download with its download-quota message. The old notebook did not stop on errors, so I cancelled it by hand before it reached the GPU steps.
- Fixes: mirror fallback with a counts check (D-011), and a notebook that stops at the first failing command.

## Run 2, attempt 2 · Phase 1 baseline (rerun) · pending
- Same config plus `max_det: 1000` during validation (D-010). Committed Kaggle run.
