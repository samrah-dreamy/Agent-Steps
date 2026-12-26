"""Local practice tests; replace with the instructor's reference when available."""

from detect import detect


def test_detect_returns_list():
    result = detect("images/street.jpg")

    assert isinstance(result, list)


def test_detection_structure():
    results = detect("images/street.jpg")

    assert len(results) > 0

    for item in results:
        assert isinstance(item, dict)
        assert isinstance(item["label"], str)
        assert isinstance(item["confidence"], float)
        assert 0 <= item["confidence"] <= 1
        assert isinstance(item["box"], list)
        assert len(item["box"]) == 4
