"""Dataset statistics: class balance and object size, in original pixels and at network input size.

Size buckets use the COCO area thresholds (small < 32^2, medium < 96^2, large otherwise),
applied to the box area. COCO itself uses mask area, so these buckets are close to, not
identical to, COCO's APs/APm/APl split.

The "at input size" view rescales each box by ``input_size / max(img_w, img_h)``, the
letterbox scale the detector applies. It answers the question that matters on the edge:
how many pixels does an object actually get once the image is shrunk to 640?
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

SMALL_MAX_AREA = 32 * 32
MEDIUM_MAX_AREA = 96 * 96
BUCKETS = ("small", "medium", "large")


def size_bucket(area: float) -> str:
    if area < SMALL_MAX_AREA:
        return "small"
    if area < MEDIUM_MAX_AREA:
        return "medium"
    return "large"


@dataclass
class ImageBoxes:
    width: int
    height: int
    boxes: list[tuple[int, float, float]] = field(default_factory=list)  # (class, w_px, h_px)


def summarize(images: list[ImageBoxes], class_names: tuple[str, ...], input_size: int = 640) -> dict:
    """Aggregate statistics over one split. All values are counts or derived from counts."""
    class_counts: Counter[int] = Counter()
    buckets_orig: Counter[str] = Counter()
    buckets_input: Counter[str] = Counter()
    resolutions: Counter[str] = Counter()
    sqrt_areas: list[float] = []
    sqrt_areas_input: list[float] = []
    per_image: list[int] = []

    for img in images:
        resolutions[f"{img.width}x{img.height}"] += 1
        per_image.append(len(img.boxes))
        scale = input_size / max(img.width, img.height)
        for cls, w, h in img.boxes:
            area = w * h
            class_counts[cls] += 1
            buckets_orig[size_bucket(area)] += 1
            buckets_input[size_bucket(area * scale * scale)] += 1
            sqrt_areas.append(area**0.5)
            sqrt_areas_input.append(area**0.5 * scale)

    n_boxes = int(sum(class_counts.values()))

    def pct(values: list[float]) -> dict[str, float]:
        if not values:
            return {}
        p = np.percentile(values, [10, 50, 90])
        return {"p10": round(float(p[0]), 2), "p50": round(float(p[1]), 2), "p90": round(float(p[2]), 2)}

    def bucket_dict(counter: Counter[str]) -> dict[str, dict[str, float]]:
        return {
            b: {"count": counter[b], "share": round(counter[b] / n_boxes, 4) if n_boxes else 0.0}
            for b in BUCKETS
        }

    return {
        "images": len(images),
        "boxes": n_boxes,
        "boxes_per_image": {
            "mean": round(float(np.mean(per_image)), 2) if per_image else 0.0,
            "median": float(np.median(per_image)) if per_image else 0.0,
            "max": int(max(per_image)) if per_image else 0,
        },
        "class_counts": {name: class_counts[i] for i, name in enumerate(class_names)},
        "size_buckets_original": bucket_dict(buckets_orig),
        f"size_buckets_at_{input_size}": bucket_dict(buckets_input),
        "sqrt_area_px_original": pct(sqrt_areas),
        f"sqrt_area_px_at_{input_size}": pct(sqrt_areas_input),
        "resolutions_top5": dict(resolutions.most_common(5)),
        "input_size": input_size,
    }
