"""VisDrone2019-DET annotation parsing and conversion to YOLO format.

Annotation line (from the official DET toolkit README):
    bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion

Ground-truth ``score`` is 1 if the box counts in evaluation and 0 if it is ignored.
Category 0 is "ignored regions" and 11 is "others"; neither is evaluated (DECISIONS.md D-006).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# Index i in this tuple is YOLO class i, which is VisDrone category i + 1.
CLASSES: tuple[str, ...] = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)


@dataclass(frozen=True)
class Box:
    left: float
    top: float
    width: float
    height: float
    score: int
    category: int
    truncation: int
    occlusion: int


def parse_line(line: str) -> Box | None:
    """Parse one annotation line. Returns None for blank lines.

    Some VisDrone files end lines with a trailing comma, so empty fields are dropped.
    Raises ValueError on a line that is not blank but has fewer than 8 fields.
    """
    fields = [f.strip() for f in line.strip().split(",") if f.strip() != ""]
    if not fields:
        return None
    if len(fields) < 8:
        raise ValueError(f"expected 8 fields, got {len(fields)}: {line!r}")
    left, top, width, height = (float(v) for v in fields[:4])
    score, category, truncation, occlusion = (int(float(v)) for v in fields[4:8])
    return Box(left, top, width, height, score, category, truncation, occlusion)


def drop_reason(box: Box) -> str | None:
    """Why a ground-truth box is excluded from training, or None if it is kept."""
    if box.category == 0:
        return "ignored_region"
    if box.category == 11:
        return "others"
    if not 1 <= box.category <= 10:
        return "unknown_category"
    if box.score == 0:
        return "score_zero"
    if box.width <= 0 or box.height <= 0:
        return "non_positive_size"
    return None


def to_yolo(box: Box, img_w: int, img_h: int) -> tuple[int, float, float, float, float] | None:
    """Convert a kept box to (class, x_center, y_center, w, h), normalized to [0, 1].

    The box is clipped to the image first. Returns None if nothing is left after clipping.
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"invalid image size {img_w}x{img_h}")
    x1 = min(max(box.left, 0.0), img_w)
    y1 = min(max(box.top, 0.0), img_h)
    x2 = min(max(box.left + box.width, 0.0), img_w)
    y2 = min(max(box.top + box.height, 0.0), img_h)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    return (
        box.category - 1,
        (x1 + w / 2) / img_w,
        (y1 + h / 2) / img_h,
        w / img_w,
        h / img_h,
    )


@dataclass(frozen=True)
class SplitItem:
    stem: str
    image_path: Path
    width: int
    height: int
    annotation: str


def iter_split(split_dir: Path) -> Iterator[SplitItem]:
    """Yield every annotated image of an extracted split (``images/`` + ``annotations/``).

    Image size is read from the file header only, so this is fast on the full split.
    Raises FileNotFoundError if an annotation has no matching image.
    """
    from PIL import Image  # local import: keeps the parsing functions dependency-free

    split_dir = Path(split_dir)
    for ann_path in sorted((split_dir / "annotations").glob("*.txt")):
        img_path = split_dir / "images" / f"{ann_path.stem}.jpg"
        if not img_path.exists():
            raise FileNotFoundError(f"no image for {ann_path}")
        with Image.open(img_path) as im:
            width, height = im.size
        yield SplitItem(ann_path.stem, img_path, width, height, ann_path.read_text(encoding="utf-8"))


def convert_annotation(text: str, img_w: int, img_h: int) -> tuple[list[str], dict[str, int]]:
    """Convert one annotation file's text to YOLO label lines.

    Returns the label lines and a count of kept and dropped boxes by reason.
    """
    lines: list[str] = []
    counts: dict[str, int] = {"kept": 0}
    for raw in text.splitlines():
        box = parse_line(raw)
        if box is None:
            continue
        reason = drop_reason(box)
        yolo = to_yolo(box, img_w, img_h) if reason is None else None
        if reason is None and yolo is None:
            reason = "outside_image"
        if reason is not None:
            counts[reason] = counts.get(reason, 0) + 1
            continue
        cls, xc, yc, w, h = yolo
        lines.append(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        counts["kept"] += 1
    return lines, counts
