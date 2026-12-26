# Author: Ahmed
"""Deep 3-stage VGG-style CNN with BatchNorm, global average pooling, and dropout.

Author: Ahmed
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


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Create a Conv 3x3 + BatchNorm + ReLU block.

    Author: Ahmed
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class DeepCNN(nn.Module):
    """Three-stage CNN (64, 128, 256 channels, two conv layers per stage) with GAP.

    Author: Ahmed
    """

    def __init__(self, dropout: float = 0.4, num_classes: int = NUM_CLASSES) -> None:
        """Initialize convolutional stages, global average pooling, and classifier.

        Author: Ahmed
        """
        super().__init__()
        self.stage1 = nn.Sequential(
            _conv_block(1, 64),
            _conv_block(64, 64),
            nn.MaxPool2d(2),  # 14x14
        )
        self.stage2 = nn.Sequential(
            _conv_block(64, 128),
            _conv_block(128, 128),
            nn.MaxPool2d(2),  # 7x7
        )
        self.stage3 = nn.Sequential(
            _conv_block(128, 256),
            _conv_block(256, 256),
            nn.MaxPool2d(2),  # 3x3
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on (B, 1, 28, 28) tensors in [0, 1].

        Author: Ahmed
        """
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.gap(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


def _predict_torch(model: nn.Module, images_uint8: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Predict class indices 0-23 for uint8 images (N, 28, 28).

    Author: Ahmed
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


def load(name: str = "deep_cnn", models_dir: Path = MODELS_DIR) -> Callable[[np.ndarray], np.ndarray]:
    """Load saved DeepCNN checkpoint and return predict(images_uint8).

    Author: Ahmed
    """
    if name != "deep_cnn":
        raise ValueError(f"Unknown deep_cnn model: {name!r}")
    model = DeepCNN(dropout=0.4, num_classes=NUM_CLASSES)
    state = torch.load(Path(models_dir) / "deep_cnn.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)

    def predict(images_uint8: np.ndarray) -> np.ndarray:
        """Predict labels 0-23 using saved DeepCNN model.

        Author: Ahmed
        """
        return _predict_torch(model, images_uint8)

    return predict


def train(smoke: bool = False) -> None:
    """Train DeepCNN with AdamW, ReduceLROnPlateau, early stopping, and augmentation.

    Author: Ahmed
    """
    set_seed(SEED)
    out_results = ROOT / "scratch" / "deep_cnn" if smoke else RESULTS_DIR
    out_models = ROOT / "scratch" / "deep_cnn" / "models" if smoke else MODELS_DIR
    out_figs = ROOT / "scratch" / "deep_cnn" if smoke else FIGURES_DIR
    out_results.mkdir(parents=True, exist_ok=True)
    out_models.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    _, _, X_val, y_val = load_split()
    train_loader, val_loader = get_loaders(augment=True, batch_size=128)
    if smoke:
        X_val, y_val = X_val[:256], y_val[:256]
        train_loader = DataLoader(
            Subset(train_loader.dataset, range(512)), batch_size=128, shuffle=False
        )
        val_loader = DataLoader(
            Subset(val_loader.dataset, range(256)), batch_size=128, shuffle=False
        )

    model = DeepCNN(dropout=0.4, num_classes=NUM_CLASSES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    epochs = 1 if smoke else 40
    patience = 8
    history = fit(
        model,
        train_loader,
        val_loader,
        name="deep_cnn",
        epochs=epochs,
        optimizer=optimizer,
        scheduler=scheduler,
        patience=patience,
        out_dir=out_results,
        figures_dir=out_figs,
    )

    ckpt_path = out_models / "deep_cnn.pt"
    torch.save(model.state_dict(), ckpt_path)
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    preds = _predict_torch(model, X_val)
    rec = evaluate_and_log(
        "deep_cnn",
        y_val,
        preds,
        "val",
        {
            "channels": [64, 128, 256],
            "convs_per_stage": 2,
            "pooling": "maxpool + global_avg_pool",
            "dropout": 0.4,
            "optimizer": "AdamW",
            "lr": 1e-3,
            "weight_decay": 1e-2,
            "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3)",
            "epochs_max": epochs,
            "best_epoch": history["best_epoch"],
            "patience": patience,
            "augment": True,
            "checkpoint_mb": round(size_mb, 2),
        },
        out_dir=out_results,
    )
    plot_confusion(
        np.array(rec["confusion_matrix"]),
        "Deep CNN - Validation Confusion Matrix",
        out_figs / "deep_cnn_val_cm.png",
    )
    print(
        f"[deep_cnn] val accuracy={rec['accuracy']:.6f} "
        f"macro_f1={rec['macro_f1']:.6f} checkpoint={size_mb:.2f} MB"
    )


def main() -> None:
    """CLI entry point for DeepCNN training.

    Author: Ahmed
    """
    parser = argparse.ArgumentParser(description="Train DeepCNN model.")
    parser.add_argument(
        "--smoke", action="store_true", help="Run a quick 1-epoch smoke test in scratch/."
    )
    args = parser.parse_args()
    train(smoke=args.smoke)


if __name__ == "__main__":
    main()
