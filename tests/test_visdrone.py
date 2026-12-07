import pytest

from uavperc.visdrone import CLASSES, Box, convert_annotation, drop_reason, parse_line, to_yolo


def test_parse_line_basic():
    box = parse_line("684,8,273,116,1,4,0,1")
    assert box == Box(684, 8, 273, 116, 1, 4, 0, 1)


def test_parse_line_trailing_comma_and_spaces():
    assert parse_line(" 10, 20, 30, 40, 1, 1, 0, 2,\n") == Box(10, 20, 30, 40, 1, 1, 0, 2)


def test_parse_line_blank_returns_none():
    assert parse_line("   \n") is None


def test_parse_line_too_few_fields_raises():
    with pytest.raises(ValueError):
        parse_line("1,2,3")


@pytest.mark.parametrize(
    "category,score,w,h,expected",
    [
        (0, 1, 10, 10, "ignored_region"),
        (11, 1, 10, 10, "others"),
        (12, 1, 10, 10, "unknown_category"),
        (4, 0, 10, 10, "score_zero"),
        (4, 1, 0, 10, "non_positive_size"),
        (4, 1, 10, 10, None),
    ],
)
def test_drop_reason(category, score, w, h, expected):
    assert drop_reason(Box(0, 0, w, h, score, category, 0, 0)) == expected


def test_to_yolo_maps_category_and_normalizes():
    # car (category 4) -> YOLO class 3, box 100x50 at (100, 50) in a 1000x500 image
    cls, xc, yc, w, h = to_yolo(Box(100, 50, 100, 50, 1, 4, 0, 0), 1000, 500)
    assert CLASSES[cls] == "car"
    assert (xc, yc, w, h) == pytest.approx((0.15, 0.15, 0.1, 0.1))


def test_to_yolo_clips_to_image():
    # box spills past the right and bottom edges of a 100x100 image
    cls, xc, yc, w, h = to_yolo(Box(90, 80, 20, 40, 1, 1, 0, 0), 100, 100)
    assert (xc, yc, w, h) == pytest.approx((0.95, 0.9, 0.1, 0.2))


def test_to_yolo_fully_outside_returns_none():
    assert to_yolo(Box(150, 10, 20, 20, 1, 1, 0, 0), 100, 100) is None


def test_to_yolo_invalid_image_size_raises():
    with pytest.raises(ValueError):
        to_yolo(Box(0, 0, 1, 1, 1, 1, 0, 0), 0, 100)


def test_convert_annotation_counts_and_lines():
    text = "\n".join(
        [
            "0,0,10,10,1,4,0,0",  # kept: car
            "0,0,10,10,0,4,0,0",  # score 0
            "0,0,10,10,1,0,0,0",  # ignored region
            "0,0,10,10,1,11,0,0",  # others
            "500,500,10,10,1,1,0,0",  # outside a 100x100 image
            "",
        ]
    )
    lines, counts = convert_annotation(text, 100, 100)
    assert lines == ["3 0.050000 0.050000 0.100000 0.100000"]
    assert counts == {
        "kept": 1,
        "score_zero": 1,
        "ignored_region": 1,
        "others": 1,
        "outside_image": 1,
    }
