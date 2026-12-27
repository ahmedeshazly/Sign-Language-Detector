# Author: Ahmed
"""Grad-CAM visualizations for frozen deep_cnn on 4 correct and 4 wrong external images.

Author: Ahmed
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.common import DEVICE, FIGURES_DIR, LETTERS, MODELS_DIR, NUM_CLASSES, SEED, set_seed
from src.deep_cnn import DeepCNN, _predict_torch
from src.external_data import EXTERNAL_DIR, load_external
from src.gradcam import GradCAM


def run_external_gradcam(
    external_dir: Path = EXTERNAL_DIR,
    models_dir: Path = MODELS_DIR,
    out_path: Path = FIGURES_DIR / "paper" / "gradcam_external_deep_cnn.png",
) -> Path:
    """Generate 4 correct + 4 wrong Grad-CAM overlays for deep_cnn on external data.

    Author: Ahmed
    """
    set_seed(SEED)
    X_ext, y_ext = load_external(external_dir)

    model = DeepCNN(dropout=0.4, num_classes=NUM_CLASSES).to(DEVICE)
    state = torch.load(Path(models_dir) / "deep_cnn.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    y_pred = _predict_torch(model, X_ext)
    correct_idxs = np.where(y_pred == y_ext)[0]
    wrong_idxs = np.where(y_pred != y_ext)[0]

    rng = np.random.default_rng(SEED)
    chosen_correct = np.sort(rng.choice(correct_idxs, size=min(4, len(correct_idxs)), replace=False))
    chosen_wrong = np.sort(rng.choice(wrong_idxs, size=min(4, len(wrong_idxs)), replace=False))

    target_layer = model.stage3[1][0]
    cam_extractor = GradCAM(model, target_layer)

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
                img = X_ext[idx]
                x_t = (
                    torch.from_numpy(img)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .float()
                    .div(255.0)
                    .to(DEVICE)
                )
                true_cls = int(y_ext[idx])
                pred_cls = int(y_pred[idx])
                heatmap, _, conf = cam_extractor.compute(x_t, pred_cls)

                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                ax.imshow(heatmap, cmap="jet", alpha=0.42, vmin=0, vmax=1)
                ax.set_title(
                    f"{label}: True {LETTERS[true_cls]} / Pred {LETTERS[pred_cls]} ({conf:.2f})",
                    fontsize=9,
                )
                ax.axis("off")
    finally:
        cam_extractor.close()

    fig.suptitle("Deep CNN Grad-CAM on External ASL Alphabet Test (stage3[1][0])", fontsize=12)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


if __name__ == "__main__":
    run_external_gradcam()
