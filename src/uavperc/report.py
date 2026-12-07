"""Turn Ultralytics validation metrics into plain JSON and a markdown table.

Kept free of any Ultralytics import so it can be unit-tested with a stand-in object.
"""

from __future__ import annotations


def box_metrics_to_dict(box, names: dict[int, str]) -> dict:
    """Extract overall and per-class AP from an Ultralytics ``metrics.box`` object.

    ``box.ap50`` and ``box.ap`` hold one value per class listed in ``box.ap_class_index``
    (classes with ground truth in the split). Classes absent from the split get ``None``.
    """
    per_class = {name: {"ap50": None, "ap50_95": None} for name in names.values()}
    for i, cls in enumerate(box.ap_class_index):
        name = names[int(cls)]
        per_class[name] = {"ap50": round(float(box.ap50[i]), 4), "ap50_95": round(float(box.ap[i]), 4)}
    return {
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "per_class": per_class,
    }


def metrics_markdown(metrics: dict) -> str:
    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}"

    lines = [
        f"| metric | value |",
        f"|---|---|",
        f"| mAP50 | {fmt(metrics['map50'])} |",
        f"| mAP50-95 | {fmt(metrics['map50_95'])} |",
        "",
        "| class | AP50 | AP50-95 |",
        "|---|---|---|",
    ]
    for name, ap in metrics["per_class"].items():
        lines.append(f"| {name} | {fmt(ap['ap50'])} | {fmt(ap['ap50_95'])} |")
    return "\n".join(lines) + "\n"
