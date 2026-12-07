"""Compute dataset statistics for extracted VisDrone2019-DET splits.

Counts only the boxes kept for training (same filter as the converter), clipped to the image.
Writes ``<out>/<split>.json``, ``<out>/<split>_classes.png``, ``<out>/<split>_sizes.png``
and a combined ``<out>/summary.md``.

    python scripts/dataset_stats.py data/raw/VisDrone2019-DET-train data/raw/VisDrone2019-DET-val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from uavperc.stats import BUCKETS, ImageBoxes, summarize  # noqa: E402
from uavperc.visdrone import CLASSES, drop_reason, iter_split, parse_line, to_yolo  # noqa: E402


def load_split(split_dir: Path) -> list[ImageBoxes]:
    images = []
    for item in iter_split(split_dir):
        boxes = []
        for raw in item.annotation.splitlines():
            box = parse_line(raw)
            if box is None or drop_reason(box) is not None:
                continue
            yolo = to_yolo(box, item.width, item.height)
            if yolo is None:
                continue
            cls, _, _, w, h = yolo
            boxes.append((cls, w * item.width, h * item.height))
        images.append(ImageBoxes(item.width, item.height, boxes))
    if not images:
        raise SystemExit(f"no annotations found under {split_dir / 'annotations'}")
    return images


def plot_classes(stats: dict, title: str, path: Path) -> None:
    names = list(stats["class_counts"])
    counts = [stats["class_counts"][n] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, counts, color="#4C78A8")
    ax.set_ylabel("boxes")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_sizes(images: list[ImageBoxes], input_size: int, title: str, path: Path) -> None:
    orig, scaled = [], []
    for img in images:
        scale = input_size / max(img.width, img.height)
        for _, w, h in img.boxes:
            orig.append((w * h) ** 0.5)
            scaled.append((w * h) ** 0.5 * scale)
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = [2**(i / 4) for i in range(0, 41)]  # 1 px .. 1024 px, log-spaced
    ax.hist(orig, bins=bins, alpha=0.6, label="original image", color="#4C78A8")
    ax.hist(scaled, bins=bins, alpha=0.6, label=f"after resize to {input_size}", color="#F58518")
    for edge in (32, 96):
        ax.axvline(edge, color="gray", linestyle="--", linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("sqrt(box area) in pixels (dashed: COCO small/medium edges)")
    ax.set_ylabel("boxes")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summary_markdown(all_stats: dict[str, dict]) -> str:
    input_size = next(iter(all_stats.values()))["input_size"]
    rows = [
        "| split | images | boxes | boxes/img (mean) | "
        + " | ".join(f"{b} (orig)" for b in BUCKETS)
        + " | "
        + " | ".join(f"{b} (@{input_size})" for b in BUCKETS)
        + " |",
        "|---" * (4 + 2 * len(BUCKETS)) + "|",
    ]
    for split, s in all_stats.items():
        orig = s["size_buckets_original"]
        inp = s[f"size_buckets_at_{input_size}"]
        rows.append(
            f"| {split} | {s['images']} | {s['boxes']} | {s['boxes_per_image']['mean']} | "
            + " | ".join(f"{orig[b]['share']:.1%}" for b in BUCKETS)
            + " | "
            + " | ".join(f"{inp[b]['share']:.1%}" for b in BUCKETS)
            + " |"
        )
    rows += ["", "| class | " + " | ".join(all_stats) + " |", "|---" * (1 + len(all_stats)) + "|"]
    for name in CLASSES:
        rows.append(f"| {name} | " + " | ".join(str(s["class_counts"][name]) for s in all_stats.values()) + " |")
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("splits", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/dataset_stats"))
    parser.add_argument("--input-size", type=int, default=640)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    all_stats = {}
    for split_dir in args.splits:
        name = split_dir.name.replace("VisDrone2019-DET-", "")
        images = load_split(split_dir)
        stats = summarize(images, CLASSES, input_size=args.input_size)
        all_stats[name] = stats
        (args.out / f"{name}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        plot_classes(stats, f"VisDrone2019-DET {name}: boxes per class", args.out / f"{name}_classes.png")
        plot_sizes(images, args.input_size, f"VisDrone2019-DET {name}: object size", args.out / f"{name}_sizes.png")
        print(f"{name}: {stats['images']} images, {stats['boxes']} boxes")
    (args.out / "summary.md").write_text(summary_markdown(all_stats), encoding="utf-8")


if __name__ == "__main__":
    main()
