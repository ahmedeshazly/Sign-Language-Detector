# Author: Ahmed
"""Grad-CAM visualizations for deep_cnn on 4 correct and 4 wrong test samples.

Hooks the last convolutional layer of DeepCNN (stage3[1][0], 7x7 feature maps)
and saves a combined overlay figure to figures/gradcam_deep_cnn.png.

Author: Ahmed
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.common import (
    DEVICE,
    FIGURES_DIR,
    LETTERS,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    SEED,
    load_csv,
    set_seed,
)
from src.deep_cnn import DeepCNN


class GradCAM:
    """Minimal Grad-CAM extractor for a target PyTorch convolutional layer.

    Author: Ahmed
    """

    def __init__(self, model: DeepCNN, target_layer: torch.nn.Module) -> None:
        """Register forward and backward hooks on the target layer.

        Author: Ahmed
        """
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        """Store forward activations from target layer.

        Author: Ahmed
        """
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        """Store backward gradients flowing into target layer.

        Author: Ahmed
        """
        self.gradients = grad_output[0].detach()

    def compute(self, x: torch.Tensor, class_idx: int) -> Tuple[np.ndarray, int, float]:
        """Compute normalized 28x28 Grad-CAM heatmap for a single (1,1,28,28) tensor.

        Author: Ahmed
        """
        self.model.zero_grad()
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)
        pred_idx = int(logits.argmax(dim=1).item())
        conf = float(probs[0, pred_idx].item())

        score = logits[0, class_idx]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(28, 28), mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam, pred_idx, conf

    def close(self) -> None:
        """Remove registered PyTorch hooks.

        Author: Ahmed
        """
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def run_gradcam(models_dir: Path = MODELS_DIR) -> Path:
    """Generate 4 correct + 4 wrong Grad-CAM overlays for deep_cnn on test data.

    Author: Ahmed
    """
    set_seed(SEED)
    pred_path = RESULTS_DIR / "predictions" / "deep_cnn_test.npy"
    if not pred_path.exists():
        raise FileNotFoundError(
            "deep_cnn_test.npy not found. Run `python -m src.evaluate_final --run-test` first."
        )

    X_test, y_test = load_csv("test")
    y_pred = np.load(pred_path)

    model = DeepCNN(dropout=0.4, num_classes=NUM_CLASSES).to(DEVICE)
    state = torch.load(Path(models_dir) / "deep_cnn.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    # Hook last Conv2d layer inside stage3 (before MaxPool -> 7x7 spatial resolution)
    target_layer = model.stage3[1][0]
    cam_extractor = GradCAM(model, target_layer)

    correct_idxs = np.where(y_pred == y_test)[0]
    wrong_idxs = np.where(y_pred != y_test)[0]

    rng = np.random.default_rng(SEED)
    chosen_correct = np.sort(rng.choice(correct_idxs, size=min(4, len(correct_idxs)), replace=False))
    chosen_wrong = np.sort(rng.choice(wrong_idxs, size=min(4, len(wrong_idxs)), replace=False))

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8))
    groups = [("Correct", chosen_correct), ("Wrong", chosen_wrong)]

    try:
        for row, (label, idxs) in enumerate(groups):
            for col in range(4):
                ax = axes[row, col]
                if col >= len(idxs):
                    ax.axis("off")
                    continue
                idx = int(idxs[col])
                img = X_test[idx]
                x_t = (
                    torch.from_numpy(img)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .float()
                    .div(255.0)
                    .to(DEVICE)
                )
                true_cls = int(y_test[idx])
                pred_cls = int(y_pred[idx])
                heatmap, _, conf = cam_extractor.compute(x_t, pred_cls)

                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                ax.imshow(heatmap, cmap="jet", alpha=0.42, vmin=0, vmax=1)
                ax.set_title(
                    f"{label} #{idx}\nT:{LETTERS[true_cls]} P:{LETTERS[pred_cls]} ({conf:.2f})",
                    fontsize=9,
                )
                ax.axis("off")
    finally:
        cam_extractor.close()

    fig.suptitle("Deep CNN Grad-CAM (last conv layer: stage3[1][0])", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "gradcam_deep_cnn.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[gradcam] Saved {out_path}")
    return out_path


if __name__ == "__main__":
    run_gradcam()
