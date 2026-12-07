"""Write the Ultralytics dataset YAML with an absolute root.

Ultralytics resolves a relative ``path`` against its own global datasets directory, not the
YAML's location, so the root is always written as an absolute path for the machine in use
(Kaggle, a laptop, the Pi).
"""

from __future__ import annotations

from pathlib import Path

import yaml

from uavperc.visdrone import CLASSES

SPLIT_DIRS = {
    "train": "VisDrone2019-DET-train/images",
    "val": "VisDrone2019-DET-val/images",
    "test": "VisDrone2019-DET-test-dev/images",
}


def write_data_yaml(data_root: Path, out_path: Path) -> Path:
    data_root = Path(data_root).resolve()
    content = {
        "path": data_root.as_posix(),
        **SPLIT_DIRS,
        "names": dict(enumerate(CLASSES)),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return out_path
