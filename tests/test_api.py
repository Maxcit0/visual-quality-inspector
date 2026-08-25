import io

from fastapi.testclient import TestClient
from PIL import Image

from visual_quality_inspector.api import app

client = TestClient(app)


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (180, 180, 180)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_predict_returns_class_probability_and_explanation() -> None:
    response = client.post("/predict", files={"file": ("sample.png", png_bytes(), "image/png")})

    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"normal", "defect"}
    assert 0 <= body["probability"] <= 1
    assert body["heatmap_data_url"].startswith("data:image/png;base64,")


def test_predict_rejects_corrupt_payload() -> None:
    response = client.post("/predict", files={"file": ("broken.png", b"broken", "image/png")})
    assert response.status_code == 422
