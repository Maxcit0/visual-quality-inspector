from __future__ import annotations

from typing import Any


class GradCAM:
    """Generate a normalized Grad-CAM map for a PyTorch classification layer."""

    def __init__(self, model: Any, target_layer: Any) -> None:
        self.model = model
        self.activations: Any = None
        self.gradients: Any = None
        self.forward_hook = target_layer.register_forward_hook(self._save_activations)
        self.backward_hook = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module: Any, _inputs: Any, output: Any) -> None:
        self.activations = output.detach()

    def _save_gradients(self, _module: Any, _grad_input: Any, grad_output: Any) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(self, image_tensor: Any, class_index: int | None = None) -> Any:
        import torch
        import torch.nn.functional as functional

        self.model.eval()
        scores = self.model(image_tensor)
        selected = scores.argmax(dim=1) if class_index is None else torch.tensor([class_index])
        target = scores.gather(1, selected.to(scores.device).view(-1, 1)).sum()
        self.model.zero_grad(set_to_none=True)
        target.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        heatmap = functional.interpolate(
            heatmap,
            size=image_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        heatmap -= heatmap.amin(dim=(2, 3), keepdim=True)
        return heatmap / heatmap.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)

    def close(self) -> None:
        self.forward_hook.remove()
        self.backward_hook.remove()
