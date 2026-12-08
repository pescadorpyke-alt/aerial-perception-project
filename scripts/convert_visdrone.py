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


def check_expected(summary: dict, expected: dict) -> list[str]:
    """Compare a split summary with reference counts. Returns mismatch messages (empty if equal)."""
    ref = expected.get(summary["split"])
    if ref is None:
        return []
    problems = []
    if summary["images"] != ref["images"]:
        problems.append(f"{summary['split']}: images {summary['images']} != expected {ref['images']}")
    if summary["boxes"] != ref["boxes"]:
        problems.append(f"{summary['split']}: boxes {summary['boxes']} != expected {ref['boxes']}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("splits", nargs="+", type=Path, help="extracted split directories")
    parser.add_argument("--expect", type=Path, help="JSON of reference counts; exit 1 on any mismatch")
    args = parser.parse_args()
    expected = json.loads(args.expect.read_text(encoding="utf-8")) if args.expect else {}
    problems = []
    for split_dir in args.splits:
        summary = convert_split(split_dir)
        print(json.dumps(summary))
        problems += check_expected(summary, expected)
    if problems:
        raise SystemExit("count check failed:\n" + "\n".join(problems))
    if expected:
        print("count check passed")


if __name__ == "__main__":
    main()
