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


def _fake_zip(zip_path, dirname="VisDrone2019-DET-val"):
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(f"{dirname}/annotations/a.txt", "1,2,3,4,1,1,0,0\n")
        zf.writestr(f"{dirname}/images/a.jpg", b"")


def test_download_falls_back_to_mirror_when_drive_fails(tmp_path, monkeypatch):
    mod = load_script()

    def drive_fails(file_id, zip_path):
        Path(zip_path).write_bytes(b"partial")  # a failed download can leave a partial file
        raise RuntimeError("Too many users have viewed or downloaded this file recently")

    monkeypatch.setattr(mod, "from_drive", drive_fails)
    monkeypatch.setattr(mod, "from_mirror", lambda dirname, zip_path: _fake_zip(zip_path, dirname))
    record = mod.download_split("val", tmp_path)
    assert record["source"] == "mirror"
    assert (tmp_path / "VisDrone2019-DET-val" / "annotations" / "a.txt").exists()
    assert not (tmp_path / "VisDrone2019-DET-val.zip").exists()


def test_download_exits_when_every_source_fails(tmp_path, monkeypatch):
    mod = load_script()

    def fail(*args):
        raise RuntimeError("down")

    monkeypatch.setattr(mod, "from_drive", fail)
    monkeypatch.setattr(mod, "from_mirror", fail)
    with pytest.raises(SystemExit):
        mod.download_split("val", tmp_path)
