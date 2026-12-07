from types import SimpleNamespace

import yaml

from uavperc.data_yaml import write_data_yaml
from uavperc.report import box_metrics_to_dict, metrics_markdown
from uavperc.visdrone import CLASSES


def test_write_data_yaml_uses_absolute_root(tmp_path):
    out = write_data_yaml(tmp_path / "raw", tmp_path / "cfg" / "visdrone.yaml")
    data = yaml.safe_load(out.read_text())
    assert data["path"] == (tmp_path / "raw").resolve().as_posix()
    assert data["val"] == "VisDrone2019-DET-val/images"
    assert data["names"][3] == "car"
    assert len(data["names"]) == len(CLASSES)


def test_box_metrics_to_dict_maps_classes_and_marks_missing():
    names = {0: "a", 1: "b", 2: "c"}
    box = SimpleNamespace(
        map50=0.5, map=0.25, ap_class_index=[0, 2], ap50=[0.6, 0.4], ap=[0.3, 0.2]
    )
    m = box_metrics_to_dict(box, names)
    assert m["map50"] == 0.5 and m["map50_95"] == 0.25
    assert m["per_class"]["a"] == {"ap50": 0.6, "ap50_95": 0.3}
    assert m["per_class"]["b"] == {"ap50": None, "ap50_95": None}
    assert m["per_class"]["c"] == {"ap50": 0.4, "ap50_95": 0.2}
    md = metrics_markdown(m)
    assert "| mAP50 | 0.500 |" in md
    assert "| b | n/a | n/a |" in md
