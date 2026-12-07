import importlib.util
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download.py"


def load_script():
    spec = importlib.util.spec_from_file_location("download", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_safe_extract_extracts_normal_archive(tmp_path):
    zpath = tmp_path / "ok.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("VisDrone2019-DET-val/annotations/a.txt", "1,2,3,4,1,1,0,0\n")
    load_script().safe_extract(zpath, tmp_path / "out")
    assert (tmp_path / "out" / "VisDrone2019-DET-val" / "annotations" / "a.txt").exists()


def test_safe_extract_rejects_path_traversal(tmp_path):
    zpath = tmp_path / "bad.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(RuntimeError):
        load_script().safe_extract(zpath, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()
