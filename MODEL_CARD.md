# Model card: Visual Quality Inspector

## Intended use

Demonstrate normal/defect classification and visual explanations on the public MVTec AD dataset. It is an educational portfolio project, not a production quality-control system.

## Primary model

- ResNet18 initialized with ImageNet weights.
- Binary classes: `normal` and `defect`.
- Primary metric: macro F1; secondary metrics: ROC-AUC, confusion matrix and inference latency.

## Data safeguards

- Split data before augmentation.
- Keep images from the same physical item in a single split where identifiers are available.
- Record dataset category and checksum with each MLflow run.

## Limitations

- Performance does not generalize to unseen factories, cameras or defect types without validation.
- Grad-CAM indicates influential regions; it is not a causal explanation.
- The API defaults to a deterministic heuristic until trained weights are supplied.

