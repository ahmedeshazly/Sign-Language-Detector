# Author: Adnan
"""Simple 3-block CNN trained without and with training-only augmentation.

Author: Adnan
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.common import (
    DEVICE,
    FIGURES_DIR,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    ROOT,
    SEED,
    get_loaders,
    load_split,
    set_seed,
)
from src.metrics import evaluate_and_log, plot_confusion
from src.train_utils import fit


class SimpleCNN(nn.Module):
    """Three-block CNN (Conv 3x3, BatchNorm, ReLU, MaxPool) with 32/64/128 channels.

    Author: Adnan
    """

    def __init__(self, dropout: float = 0.5, num_classes: int = NUM_CLASSES) -> None:
        """Initialize convolutional blocks and classifier head.

        Author: Adnan
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 3x3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on (B, 1, 28, 28) tensors in [0, 1].

        Author: Adnan
        """
        return self.classifier(self.features(x))


def _predict_torch(model: nn.Module, images_uint8: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Predict class indices 0-23 for uint8 images (N, 28, 28).

    Author: Adnan
    """
    model.eval()
    model.to(DEVICE)
    x = torch.from_numpy(np.asarray(images_uint8, dtype=np.uint8)).unsqueeze(1).float().div(255.0)
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = x[i : i + batch_size].to(DEVICE)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds).astype(np.int64)


def load(name: str, models_dir: Path = MODELS_DIR) -> Callable[[np.ndarray], np.ndarray]:
    """Load saved simple CNN checkpoint ('simple_cnn' or 'simple_cnn_aug').

    Author: Adnan
    """
    if name not in ("simple_cnn", "simple_cnn_aug"):
        raise ValueError(f"Unknown simple_cnn model: {name!r}")
    model = SimpleCNN(dropout=0.5, num_classes=NUM_CLASSES)
    state = torch.load(Path(models_dir) / f"{name}.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)

    def predict(images_uint8: np.ndarray) -> np.ndarray:
        """Predict labels 0-23 using saved SimpleCNN model.

        Author: Adnan
        """
        return _predict_torch(model, images_uint8)

    return predict


def train(smoke: bool = False) -> None:
    """Train both simple_cnn (no aug) and simple_cnn_aug (with RandomAffine).

    Author: Adnan
    """
    out_results = ROOT / "scratch" / "simple_cnn" if smoke else RESULTS_DIR
    out_models = ROOT / "scratch" / "simple_cnn" / "models" if smoke else MODELS_DIR
    out_figs = ROOT / "scratch" / "simple_cnn" if smoke else FIGURES_DIR
    out_results.mkdir(parents=True, exist_ok=True)
    out_models.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    _, _, X_val, y_val = load_split()
    if smoke:
        X_val, y_val = X_val[:256], y_val[:256]

    epochs = 1 if smoke else 30

    for name, augment in (("simple_cnn", False), ("simple_cnn_aug", True)):
        set_seed(SEED)
        train_loader, val_loader = get_loaders(augment=augment, batch_size=128)
        if smoke:
            train_loader = DataLoader(
                Subset(train_loader.dataset, range(512)), batch_size=128, shuffle=False
            )
            val_loader = DataLoader(
                Subset(val_loader.dataset, range(256)), batch_size=128, shuffle=False
            )

        model = SimpleCNN(dropout=0.5, num_classes=NUM_CLASSES)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        history = fit(
            model,
            train_loader,
            val_loader,
            name=name,
            epochs=epochs,
            optimizer=optimizer,
            patience=5,
            out_dir=out_results,
            figures_dir=out_figs,
        )
        torch.save(model.state_dict(), out_models / f"{name}.pt")

        preds = _predict_torch(model, X_val)
        rec = evaluate_and_log(
            name,
            y_val,
            preds,
            "val",
            {
                "channels": [32, 64, 128],
                "fc": 128,
                "dropout": 0.5,
                "lr": 1e-3,
                "epochs_max": epochs,
                "best_epoch": history["best_epoch"],
                "patience": 5,
                "augment": augment,
            },
            out_dir=out_results,
        )
        plot_confusion(
            np.array(rec["confusion_matrix"]),
            f"{name} - Validation Confusion Matrix",
            out_figs / f"{name}_val_cm.png",
        )
        print(f"[{name}] val accuracy={rec['accuracy']:.4f} macro_f1={rec['macro_f1']:.4f}")


def main() -> None:
    """CLI entry point for SimpleCNN training.

    Author: Adnan
    """
    parser = argparse.ArgumentParser(description="Train SimpleCNN with and without augmentation.")
    parser.add_argument("--smoke", action="store_true", help="Run a quick 1-epoch smoke test in scratch/.")
    args = parser.parse_args()
    train(smoke=args.smoke)


if __name__ == "__main__":
    main()
