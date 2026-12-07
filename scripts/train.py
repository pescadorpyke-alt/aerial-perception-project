"""Fine-tune a detector on VisDrone2019-DET with a config file.

    python scripts/train.py --config configs/baseline.yaml --data-root data/raw --project runs --name baseline
    python scripts/train.py --resume runs/baseline/weights/last.pt

Writes ``env.json`` (software, GPU, git commit) and ``train_config.json`` into the run directory.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from uavperc.data_yaml import write_data_yaml
from uavperc.env import environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--resume", type=Path, help="last.pt of an interrupted run")
    args = parser.parse_args()

    from ultralytics import YOLO

    if args.resume:
        model = YOLO(str(args.resume))
        model.train(resume=True)
        return

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_name = cfg.pop("model")
    data_yaml = write_data_yaml(args.data_root, args.project / f"{args.name}_data.yaml")

    model = YOLO(model_name)
    start = time.time()
    model.train(data=str(data_yaml), project=str(args.project.resolve()), name=args.name, exist_ok=True, **cfg)
    elapsed = time.time() - start

    save_dir = Path(model.trainer.save_dir)
    (save_dir / "env.json").write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    record = {"config_file": str(args.config), "model": model_name, **cfg, "wall_clock_seconds": round(elapsed, 1)}
    (save_dir / "train_config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"run saved to {save_dir}")


if __name__ == "__main__":
    main()
