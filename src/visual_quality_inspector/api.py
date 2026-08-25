from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile

from .inference import HeuristicDefectModel, load_image

app = FastAPI(
    title="Visual Quality Inspector",
    version="0.1.0",
    description="Explainable normal/defect image classification MVP.",
)
model = HeuristicDefectModel()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_version": model.version}


@app.post("/predict")
async def predict(file: Annotated[UploadFile, File()]) -> dict[str, object]:
    payload = await file.read()
    try:
        image = load_image(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    prediction = model.predict(image)
    return {
        "label": prediction.label,
        "probability": prediction.probability,
        "heatmap_data_url": prediction.heatmap_data_url,
        "model_version": prediction.model_version,
    }
