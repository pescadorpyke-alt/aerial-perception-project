"""Evaluate trained weights on an official VisDrone2019-DET split and save the numbers.

    python scripts/evaluate.py --weights runs/baseline/weights/best.pt --data-root data/raw \
        --split val --out results/phase1

Writes ``<out>/metrics_<split>.json`` (metrics + settings + environment) and
``<out>/metrics_<split>.md``. Uses the Ultralytics COCO-style evaluator (DECISIONS.md D-005),
which is not identical to the official VisDrone MATLAB toolkit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uavperc.data_yaml import write_data_yaml
from uavperc.env import environment
from uavperc.report import box_metrics_to_dict, metrics_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--max-det", type=int, default=1000,
        help="max detections per image; VisDrone has images above the Ultralytics default of 300 (D-010)",
    )
    parser.add_argument("--out", type=Path, default=Path("results/phase1"))
    args = parser.parse_args()

    from ultralytics import YOLO

    args.out.mkdir(parents=True, exist_ok=True)
    data_yaml = write_data_yaml(args.data_root, args.out / "_data.yaml")
    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        max_det=args.max_det,
        project=str(args.out.resolve()),
        name=f"val_{args.split}",
        exist_ok=True,
    )
    data_yaml.unlink()

    result = box_metrics_to_dict(metrics.box, metrics.names)
    result["settings"] = {
        "weights": args.weights.name,
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "max_det": args.max_det,
        "evaluator": "ultralytics model.val (COCO-style mAP)",
    }
    result["environment"] = environment()
    (args.out / f"metrics_{args.split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out / f"metrics_{args.split}.md").write_text(metrics_markdown(result), encoding="utf-8")
    print(metrics_markdown(result))


if __name__ == "__main__":
    main()
