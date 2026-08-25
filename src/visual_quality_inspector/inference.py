from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


@dataclass(frozen=True)
class Prediction:
    label: str
    probability: float
    heatmap_data_url: str
    model_version: str


def load_image(payload: bytes, max_bytes: int = 8 * 1024 * 1024) -> Image.Image:
    if not payload:
        raise ValueError("Image payload cannot be empty")
    if len(payload) > max_bytes:
        raise ValueError("Image exceeds the configured size limit")
    try:
        image = Image.open(io.BytesIO(payload))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image") from exc
    if image.format not in ALLOWED_FORMATS:
        raise ValueError(f"Unsupported image format: {image.format}")
    return image.convert("RGB")


class HeuristicDefectModel:
    """Offline demo model; production loads the trained PyTorch artifact."""

    version = "heuristic-v1"

    def predict(self, image: Image.Image) -> Prediction:
        resized = image.resize((224, 224))
        grayscale = np.asarray(resized.convert("L"), dtype=np.float32) / 255.0
        blurred = (
            np.asarray(
                resized.convert("L").filter(ImageFilter.GaussianBlur(radius=5)), dtype=np.float32
            )
            / 255.0
        )
        residual = np.abs(grayscale - blurred)
        anomaly_score = float(np.clip(residual.mean() * 7.5, 0.0, 1.0))
        label = "defect" if anomaly_score >= 0.35 else "normal"
        confidence = anomaly_score if label == "defect" else 1.0 - anomaly_score
        heatmap = Image.fromarray(np.uint8(np.clip(residual * 8.0, 0, 1) * 255), mode="L")
        heatmap = heatmap.resize(image.size).convert("RGB")
        buffer = io.BytesIO()
        heatmap.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode()
        return Prediction(
            label, round(confidence, 4), f"data:image/png;base64,{encoded}", self.version
        )
