# aerial-perception-project

Real-time small-object detection on drone imagery, measured on an edge device: accuracy, latency, size and memory, side by side.

Applications in scope: search and rescue, traffic monitoring, agriculture.

**Status:** Phase 1 (baseline) pipeline ready; training not yet run. No results yet: this README gets tables only when a script in the repo produces them.

## Reproduce (Phase 1)
On Kaggle, run [notebooks/phase1_kaggle.ipynb](notebooks/phase1_kaggle.ipynb) with GPU and Internet on. Locally:
```bash
pip install -r requirements-train.txt && pip install -e .
python scripts/download.py --splits train val --out data/raw
python scripts/convert_visdrone.py data/raw/VisDrone2019-DET-train data/raw/VisDrone2019-DET-val
python scripts/dataset_stats.py data/raw/VisDrone2019-DET-train data/raw/VisDrone2019-DET-val
python scripts/train.py --config configs/baseline.yaml --data-root data/raw
python scripts/evaluate.py --weights runs/baseline/weights/best.pt --data-root data/raw --split val
pytest
```

- Plan: [docs/PLAN.md](docs/PLAN.md)
- Trade-offs: [DECISIONS.md](DECISIONS.md)
- Licensing and data terms: [docs/LICENSING.md](docs/LICENSING.md)

## Data
VisDrone2019-DET. Not redistributed here; register and download from the official source. Please cite:
Zhu et al., "Detection and Tracking Meet Drones Challenge", IEEE TPAMI, 2021.
