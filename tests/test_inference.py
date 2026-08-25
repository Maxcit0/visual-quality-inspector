import io

from PIL import Image

from visual_quality_inspector.inference import HeuristicDefectModel, load_image


def image_bytes(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_valid_image_produces_explainable_prediction() -> None:
    image = load_image(image_bytes((180, 180, 180)))
    prediction = HeuristicDefectModel().predict(image)

    assert prediction.label in {"normal", "defect"}
    assert 0 <= prediction.probability <= 1
    assert prediction.heatmap_data_url.startswith("data:image/png;base64,")


def test_corrupt_image_is_rejected() -> None:
    try:
        load_image(b"not-an-image")
    except ValueError as exc:
        assert "Invalid or corrupted image" in str(exc)
    else:
        raise AssertionError("Corrupt payload should fail")


def test_empty_image_is_rejected() -> None:
    try:
        load_image(b"")
    except ValueError as exc:
        assert "cannot be empty" in str(exc)
    else:
        raise AssertionError("Empty payload should fail")
