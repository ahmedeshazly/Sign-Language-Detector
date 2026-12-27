# Author: Ahmed
"""Paper CNN (Paul, Mohan, Sehgal 2020, Fig. 2) and training for two augmentations.

Author: Ahmed
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from src.common import (
    DEVICE,
    FIGURES_DIR,
    LETTERS,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    ROOT,
    SEED,
    SignLanguageDataset,
    _seed_worker,
    load_split,
    set_seed,
)
from src.metrics import evaluate_and_log, plot_confusion
from src.train_utils import _plot_curves

PAPER_MODELS: List[str] = ["paper_cnn_paperaug", "paper_cnn_ouraug"]


class PaperCNN(nn.Module):
    """Compact 3-conv + 2-dense CNN from Paul et al. (2020) Fig. 2 (171,032 params).

    Author: Ahmed
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        """Initialize convolutional and dense layers matching Fig. 2a/2b.

        Author: Ahmed
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=0),   # 28x28 -> 26x26
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # 26x26 -> 13x13
            nn.Dropout(0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=0),  # 13x13 -> 11x11
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # 11x11 -> 5x5
            nn.Dropout(0.25),
            nn.Conv2d(64, 128, kernel_size=3, padding=0), # 5x5 -> 3x3
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # 3x3 -> 1x1
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on (B, 1, 28, 28) tensors in [0, 1], returning 24 logits.

        Author: Ahmed
        """
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count.

    Author: Ahmed
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _get_augmentation(variant: str) -> transforms.Compose:
    """Build training-only augmentation for paper_cnn_paperaug or paper_cnn_ouraug.

    Author: Ahmed
    """
    if variant == "paper_cnn_paperaug":
        return transforms.Compose(
            [
                transforms.RandomRotation(degrees=20),
                transforms.RandomCrop(size=20),
                transforms.Resize(size=(28, 28), antialias=True),
                transforms.ColorJitter(contrast=(0.9, 1.1)),
            ]
        )
    if variant == "paper_cnn_ouraug":
        return transforms.RandomAffine(
            degrees=10,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1),
        )
    raise ValueError(f"Unknown paper_cnn variant: {variant!r}")


def _build_loaders(variant: str, batch_size: int = 128, smoke: bool = False) -> tuple[DataLoader, DataLoader]:
    """Build deterministic train/val DataLoaders for the given augmentation variant.

    Author: Ahmed
    """
    set_seed(SEED)
    X_train, y_train, X_val, y_val = load_split()
    train_ds = SignLanguageDataset(X_train, y_train, transform=_get_augmentation(variant))
    val_ds = SignLanguageDataset(X_val, y_val, transform=None)

    if smoke:
        train_ds = Subset(train_ds, range(512))
        val_ds = Subset(val_ds, range(256))

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=not smoke,
        num_workers=0,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        worker_init_fn=_seed_worker,
    )
    return train_loader, val_loader


def _fit_paper(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    name: str,
    epochs: int,
    out_results: Path,
    out_figs: Path,
) -> Dict[str, Any]:
    """Train PaperCNN with Adam(1e-3, eps=1e-7) and ReduceLROnPlateau on val_acc.

    Restores weights with the highest validation accuracy.

    Author: Ahmed
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-7)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.2, patience=5
    )
    model.to(DEVICE)

    history: Dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "best_epoch": 0,
        "best_val_acc": -1.0,
    }

    best_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            bs = yb.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())
            tr_total += bs

        train_loss = tr_loss_sum / max(tr_total, 1)
        train_acc = tr_correct / max(tr_total, 1)

        model.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                loss = criterion(logits, yb)
                bs = yb.size(0)
                val_loss_sum += float(loss.item()) * bs
                val_correct += int((logits.argmax(dim=1) == yb).sum().item())
                val_total += bs

        val_loss = val_loss_sum / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch
            history["best_val_acc"] = best_acc

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[{name}] Epoch {epoch}/{epochs} lr={lr_now:.1e} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    model.load_state_dict(best_state)
    with open(out_results / f"{name}_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    _plot_curves(history, name, out_figs / f"{name}_curves.png")
    return history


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


def load(name: str, models_dir: Path = MODELS_DIR) -> Callable[[np.ndarray], np.ndarray]:
    """Load saved PaperCNN checkpoint and return predict(images_uint8).

    Author: Ahmed
    """
    if name not in PAPER_MODELS:
        raise ValueError(f"Unknown paper_cnn model: {name!r}")
    model = PaperCNN(num_classes=NUM_CLASSES)
    state = torch.load(Path(models_dir) / f"{name}.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)

    def predict(images_uint8: np.ndarray) -> np.ndarray:
        """Predict labels 0-23 using saved PaperCNN model.

        Author: Ahmed
        """
        return _predict_torch(model, images_uint8)

    return predict


def train(smoke: bool = False) -> None:
    """Train both PaperCNN variants (paperaug and ouraug) on the 80/20 split.

    Author: Ahmed
    """
    out_results = ROOT / "scratch" / "paper_cnn" if smoke else RESULTS_DIR / "paper"
    out_models = ROOT / "scratch" / "paper_cnn" / "models" if smoke else MODELS_DIR
    out_figs = ROOT / "scratch" / "paper_cnn" if smoke else FIGURES_DIR / "paper"
    out_results.mkdir(parents=True, exist_ok=True)
    out_models.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    _, _, X_val, y_val = load_split()
    if smoke:
        X_val, y_val = X_val[:256], y_val[:256]

    epochs = 1 if smoke else 40
    for variant in PAPER_MODELS:
        set_seed(SEED)
        train_loader, val_loader = _build_loaders(variant, batch_size=128, smoke=smoke)
        model = PaperCNN(num_classes=NUM_CLASSES)
        n_params = count_parameters(model)
        print(f"[{variant}] PaperCNN trainable parameters: {n_params:,}")

        history = _fit_paper(
            model,
            train_loader,
            val_loader,
            name=variant,
            epochs=epochs,
            out_results=out_results,
            out_figs=out_figs,
        )

        ckpt_path = out_models / f"{variant}.pt"
        torch.save(model.state_dict(), ckpt_path)
        size_mb = ckpt_path.stat().st_size / (1024 * 1024)

        preds = _predict_torch(model, X_val)
        rec = evaluate_and_log(
            variant,
            y_val,
            preds,
            "val",
            {
                "arch": "PaperCNN(32-64-128, FC512-24, Dropout 0.25)",
                "params": n_params,
                "augmentation": variant,
                "optimizer": "Adam(lr=1e-3, eps=1e-7)",
                "scheduler": "ReduceLROnPlateau(mode=max, factor=0.2, patience=5)",
                "epochs": epochs,
                "batch_size": 128,
                "best_epoch": history["best_epoch"],
                "best_val_acc": history["best_val_acc"],
                "checkpoint_mb": round(size_mb, 3),
                "smoke": smoke,
            },
            out_dir=out_results,
        )
        plot_confusion(
            np.array(rec["confusion_matrix"]),
            f"{variant} - Validation Confusion Matrix",
            out_figs / f"{variant}_val_cm.png",
        )
        print(
            f"[{variant}] val_acc={rec['accuracy']:.6f} macro_f1={rec['macro_f1']:.6f} "
            f"best_epoch={history['best_epoch']} size={size_mb:.2f} MB"
        )


def main() -> None:
    """CLI entry point for PaperCNN parameter check and training.

    Author: Ahmed
    """
    parser = argparse.ArgumentParser(description="Train PaperCNN (Paul et al. 2020).")
    parser.add_argument("--smoke", action="store_true", help="1-epoch smoke run to scratch/.")
    parser.add_argument(
        "--check-params", action="store_true", help="Print layer summary and param count only."
    )
    args = parser.parse_args()

    if args.check_params:
        m = PaperCNN()
        total = count_parameters(m)
        print(m)
        print(f"Total trainable parameters: {total:,}")
        return

    train(smoke=args.smoke)


if __name__ == "__main__":
    main()
