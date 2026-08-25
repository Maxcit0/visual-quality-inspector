from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a transfer-learning defect classifier")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("artifacts/defect_classifier.pt"))
    args = parser.parse_args()

    import mlflow
    import mlflow.pytorch
    import numpy as np
    import torch
    from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
    from torch import nn
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from torchvision import datasets, models
    from torchvision.models import ResNet18_Weights

    weights = ResNet18_Weights.DEFAULT
    split_datasets = {
        split: datasets.ImageFolder(args.data_dir / split, transform=weights.transforms())
        for split in ("train", "validation", "test")
    }
    classes = split_datasets["train"].classes
    if any(dataset.classes != classes for dataset in split_datasets.values()):
        raise ValueError("Train, validation and test splits must contain the same classes")
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=32,
            shuffle=split == "train",
            num_workers=2,
        )
        for split, dataset in split_datasets.items()
    }

    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    optimizer = AdamW(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    def evaluate(split: str) -> tuple[list[int], np.ndarray, list[int], list[float]]:
        model.eval()
        labels_all: list[int] = []
        probabilities_all: list[np.ndarray] = []
        predictions_all: list[int] = []
        latencies_ms: list[float] = []
        with torch.no_grad():
            for images, labels in loaders[split]:
                images = images.to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                started = perf_counter()
                logits = model(images)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (perf_counter() - started) * 1_000 / len(images)
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()
                labels_all.extend(labels.tolist())
                probabilities_all.extend(probabilities)
                predictions_all.extend(probabilities.argmax(axis=1).tolist())
                latencies_ms.extend([elapsed_ms] * len(images))
        return labels_all, np.asarray(probabilities_all), predictions_all, latencies_ms

    defect_index = classes.index("defect") if "defect" in classes else 1
    mlflow.set_experiment("visual-quality-inspector")
    with mlflow.start_run():
        mlflow.log_params(
            {
                "epochs": args.epochs,
                "architecture": "resnet18",
                "classes": classes,
                "device": device.type,
            }
        )
        for epoch in range(args.epochs):
            model.train()
            running_loss = 0.0
            for images, labels in loaders["train"]:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * images.size(0)
            epoch_loss = running_loss / len(split_datasets["train"])
            mlflow.log_metric("train_loss", epoch_loss, step=epoch)

        majority_class = Counter(split_datasets["train"].targets).most_common(1)[0][0]
        for split in ("validation", "test"):
            labels, probabilities, predictions, latencies = evaluate(split)
            average = "binary" if len(classes) == 2 else "macro"
            f1 = f1_score(labels, predictions, average=average, pos_label=defect_index)
            baseline = [majority_class] * len(labels)
            baseline_f1 = f1_score(labels, baseline, average=average, pos_label=defect_index)
            mlflow.log_metric(f"{split}_f1", f1)
            mlflow.log_metric(f"{split}_baseline_f1", baseline_f1)
            if len(classes) == 2:
                mlflow.log_metric(
                    f"{split}_roc_auc",
                    roc_auc_score(labels, probabilities[:, defect_index]),
                )
            mlflow.log_metric(f"{split}_latency_p50_ms", float(np.percentile(latencies, 50)))
            mlflow.log_metric(f"{split}_latency_p95_ms", float(np.percentile(latencies, 95)))
            mlflow.log_dict(
                {"classes": classes, "matrix": confusion_matrix(labels, predictions).tolist()},
                f"{split}_confusion_matrix.json",
            )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "classes": classes}, args.output)
        mlflow.pytorch.log_model(model, name="defect-classifier")


if __name__ == "__main__":
    main()
