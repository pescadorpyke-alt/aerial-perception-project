import pytest

from uavperc.stats import ImageBoxes, size_bucket, summarize


@pytest.mark.parametrize(
    "area,bucket",
    [(0, "small"), (32 * 32 - 1, "small"), (32 * 32, "medium"), (96 * 96 - 1, "medium"), (96 * 96, "large")],
)
def test_size_bucket_thresholds(area, bucket):
    assert size_bucket(area) == bucket


def test_summarize_counts_and_input_rescale():
    names = ("a", "b")
    images = [
        # 1280-wide image: scale to 640 is 0.5, so a 40x40 box (medium) becomes 20x20 (small)
        ImageBoxes(1280, 720, [(0, 40, 40), (1, 200, 200)]),
        ImageBoxes(640, 480, []),
    ]
    s = summarize(images, names, input_size=640)
    assert s["images"] == 2
    assert s["boxes"] == 2
    assert s["class_counts"] == {"a": 1, "b": 1}
    assert s["boxes_per_image"] == {"mean": 1.0, "median": 1.0, "max": 2}
    assert s["size_buckets_original"]["medium"]["count"] == 1
    assert s["size_buckets_original"]["large"]["count"] == 1
    assert s["size_buckets_at_640"]["small"]["count"] == 1
    assert s["size_buckets_at_640"]["large"]["count"] == 1
    assert s["size_buckets_at_640"]["small"]["share"] == 0.5
    assert s["resolutions_top5"] == {"1280x720": 1, "640x480": 1}


def test_summarize_empty_split():
    s = summarize([], ("a",))
    assert s["boxes"] == 0
    assert s["size_buckets_original"]["small"] == {"count": 0, "share": 0.0}
