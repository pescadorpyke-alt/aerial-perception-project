"""Write YOLO labels for extracted VisDrone2019-DET splits.

Labels go to ``<split>/labels/<stem>.txt`` next to ``<split>/images/``, which is the layout
Ultralytics expects, so images are never copied.

    python scripts/convert_visdrone.py data/raw/VisDrone2019-DET-train data/raw/VisDrone2019-DET-val
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from uavperc.visdrone import convert_annotation, iter_split


def convert_split(split_dir: Path) -> dict:
    labels_dir = split_dir / "labels"
    labels_dir.mkdir(exist_ok=True)
    totals: Counter[str] = Counter()
    images = 0
    for item in iter_split(split_dir):
        lines, counts = convert_annotation(item.annotation, item.width, item.height)
        (labels_dir / f"{item.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        totals.update(counts)
        images += 1
    if images == 0:
        raise SystemExit(f"no annotations found under {split_dir / 'annotations'}")
    return {"split": split_dir.name, "images": images, "boxes": dict(sorted(totals.items()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("splits", nargs="+", type=Path, help="extracted split directories")
    args = parser.parse_args()
    for split_dir in args.splits:
        print(json.dumps(convert_split(split_dir)))


if __name__ == "__main__":
    main()
