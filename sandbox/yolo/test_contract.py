"""Additional checks; the supplied test_detect.py is never edited."""
import math
import os

import pytest
from PIL import Image, ImageOps
from ultralytics import YOLO


@pytest.fixture(scope="module")
def reference_model():
    return YOLO(os.environ["YOLO_WEIGHTS"])


@pytest.mark.parametrize("flipped", [False, True], ids=["sample", "flipped"])
def test_matches_real_yolo(reference_model, tmp_path, flipped):
    from detect import detect

    path = "/workspace/images/street.jpg"
    if flipped:
        with Image.open(path) as image:
            path = str(tmp_path / "flipped.png")
            ImageOps.mirror(image).save(path)
    expected = reference_model.predict(path, device="cpu", verbose=False)[0]
    actual = detect(path)
    assert isinstance(actual, list)
    assert len(actual) == len(expected.boxes), "Detection count differs from real YOLOv8n inference"
    remaining = list(actual)
    height, width = expected.orig_shape
    for box in expected.boxes:
        label = expected.names[int(box.cls.item())]
        coordinates = box.xyxy[0].tolist()
        match = next((item for item in remaining if (
            isinstance(item, dict) and item.get("label") == label
            and isinstance(item.get("box"), list) and len(item["box"]) == 4
            and item["box"] == pytest.approx(coordinates, abs=2)
        )), None)
        assert match is not None, f"Missing matching pixel box for {label}"
        score = match["confidence"]
        assert type(score) is float and math.isfinite(score) and 0 <= score <= 1
        assert score == pytest.approx(float(box.conf.item()), abs=0.02)
        x1, y1, x2, y2 = match["box"]
        assert all(type(value) in (float, int) and math.isfinite(value) for value in match["box"])
        assert 0 <= x1 <= x2 <= width and 0 <= y1 <= y2 <= height
        remaining.remove(match)
