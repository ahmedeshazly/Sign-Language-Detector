# Author: Ahmed
"""Validation-only robustness tests for deep_cnn.

Evaluates Gaussian noise (sigma 0.05/0.1/0.2), brightness shifts (-0.2/+0.2),
and rotations (5/10/20 degrees) strictly on the validation set.

Author: Ahmed
"""

from __future__ import annotations

import json
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from torchvision.transforms import functional as TF

from src.common import DEVICE, FIGURES_DIR, MODELS_DIR, RESULTS_DIR, SEED, load_split, set_seed
from src.deep_cnn import DeepCNN


def _predict_tensor_batch(model: DeepCNN, x: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    """Predict class indices for float32 (N, 1, 28, 28) tensors in [0, 1].

    Author: Ahmed
    """
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = x[i : i + batch_size].to(DEVICE)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds).astype(np.int64)


def run_robustness() -> pd.DataFrame:
    """Run all validation-only perturbations on deep_cnn and save table + figure.

    Author: Ahmed
    """
    set_seed(SEED)
    _, _, X_val, y_val = load_split()
    x_clean = torch.from_numpy(X_val).unsqueeze(1).float().div(255.0)

    model = DeepCNN(dropout=0.4).to(DEVICE)
    state = torch.load(MODELS_DIR / "deep_cnn.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    rows: List[Dict[str, object]] = []

    # 1. Clean baseline
    pred_clean = _predict_tensor_batch(model, x_clean)
    rows.append({"perturbation": "clean", "setting": "none", "val_accuracy": float(accuracy_score(y_val, pred_clean))})

    # 2. Gaussian noise
    gen = torch.Generator().manual_seed(SEED)
    for sigma in (0.05, 0.1, 0.2):
        noise = torch.randn(x_clean.shape, generator=gen) * sigma
        x_noisy = torch.clamp(x_clean + noise, 0.0, 1.0)
        pred = _predict_tensor_batch(model, x_noisy)
        rows.append(
            {
                "perturbation": "gaussian_noise",
                "setting": f"sigma={sigma}",
                "val_accuracy": float(accuracy_score(y_val, pred)),
            }
        )

    # 3. Brightness shifts
    for delta in (-0.2, +0.2):
        x_b = torch.clamp(x_clean + delta, 0.0, 1.0)
        pred = _predict_tensor_batch(model, x_b)
        rows.append(
            {
                "perturbation": "brightness",
                "setting": f"delta={delta:+.1f}",
                "val_accuracy": float(accuracy_score(y_val, pred)),
            }
        )

    # 4. Rotations (5, 10, 20 degrees)
    for deg in (5, 10, 20):
        x_rot = torch.stack([TF.rotate(img, angle=float(deg)) for img in x_clean])
        pred = _predict_tensor_batch(model, x_rot)
        rows.append(
            {
                "perturbation": "rotation",
                "setting": f"{deg} deg",
                "val_accuracy": float(accuracy_score(y_val, pred)),
            }
        )

    df = pd.DataFrame(rows)
    df["val_accuracy"] = df["val_accuracy"].round(6)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(RESULTS_DIR / "robustness.csv", index=False)
    with open(RESULTS_DIR / "robustness.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    labels = [f"{r['perturbation']}\n{r['setting']}" for r in rows]
    accs = [float(r["val_accuracy"]) for r in rows]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(range(len(rows)), accs, color=["#4c78a8"] + ["#f58518"] * 3 + ["#54a24b"] * 2 + ["#e45756"] * 3)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Deep CNN Robustness on Validation Set (Perturbations)")
    ax.grid(axis="y", alpha=0.3)
    for bar, a in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, a + 0.015, f"{a:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig_path = FIGURES_DIR / "robustness.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(df.to_string(index=False))
    print(f"[robustness] Saved {RESULTS_DIR / 'robustness.csv'} and {fig_path}")
    return df


if __name__ == "__main__":
    run_robustness()
