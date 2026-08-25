# Visual Quality Inspector

> **ES:** Sistema explicable para clasificar productos normales y defectuosos.  
> **EN:** Explainable system for classifying normal and defective products.

## Architecture

```mermaid
flowchart LR
    IMG[Image] --> API[FastAPI validation]
    API --> M[PyTorch ResNet18]
    M --> P[Class + probability]
    M --> H[Grad-CAM heatmap]
    T[Training] --> ML[MLflow tracking]
    ML --> M
```

## Local demo

The API starts in `heuristic` mode so it can be evaluated without model weights:

```bash
uv sync --extra dev
uv run uvicorn visual_quality_inspector.api:app --reload
```

Upload a PNG, JPEG or WebP file to `POST /predict` through `http://localhost:8000/docs`.

## Training

Arrange processed MVTec images as `train/normal`, `train/defect`, `validation/...` and `test/...`, then run:

```bash
uv sync --extra training
uv run python training/train_pytorch.py --data-dir data/processed
```

The TensorFlow comparison is intentionally secondary:

```bash
uv sync --extra tensorflow
uv run python training/tensorflow_baseline.py --data-dir data/processed
```

## Portfolio evidence

- Report macro F1, ROC-AUC, confusion matrix and p50/p95 latency.
- Compare PyTorch and TensorFlow on accuracy, inference latency and artifact size.
- Include failure examples and explain why a prediction is uncertain.

## Limitations

The included local heuristic is only a smoke-test implementation. The trained PyTorch model is the portfolio artifact and must be validated on a held-out split before deployment.

