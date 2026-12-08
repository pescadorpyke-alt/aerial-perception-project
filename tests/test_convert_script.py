import importlib.util
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_visdrone.py"


def load_script():
    spec = importlib.util.spec_from_file_location("convert_visdrone", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_split(root: Path) -> Path:
    split = root / "VisDrone2019-DET-val"
    (split / "images").mkdir(parents=True)
    (split / "annotations").mkdir()
    Image.new("RGB", (200, 100)).save(split / "images" / "a.jpg")
    (split / "annotations" / "a.txt").write_text("10,10,20,20,1,1,0,0\n0,0,5,5,1,0,0,0\n")
    Image.new("RGB", (200, 100)).save(split / "images" / "b.jpg")
    (split / "annotations" / "b.txt").write_text("0,0,5,5,0,4,0,0\n")
    return split


def test_convert_split_writes_labels_and_counts(tmp_path):
    split = make_split(tmp_path)
    summary = load_script().convert_split(split)
    assert summary == {
        "split": "VisDrone2019-DET-val",
        "images": 2,
        "boxes": {"ignored_region": 1, "kept": 1, "score_zero": 1},
    }
    assert (split / "labels" / "a.txt").read_text() == "0 0.100000 0.200000 0.100000 0.200000\n"
    # an image with no kept boxes still gets an empty label file (a background image)
    assert (split / "labels" / "b.txt").read_text() == ""


def test_check_expected_reports_mismatch_and_ignores_unknown_splits():
    mod = load_script()
    summary = {"split": "s", "images": 2, "boxes": {"kept": 1}}
    assert mod.check_expected(summary, {"s": {"images": 2, "boxes": {"kept": 1}}}) == []
    assert mod.check_expected(summary, {"other": {"images": 9, "boxes": {}}}) == []
    problems = mod.check_expected(summary, {"s": {"images": 3, "boxes": {"kept": 2}}})
    assert len(problems) == 2
