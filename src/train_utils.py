# Author: Adnan
"""Reusable PyTorch training loop with early stopping and curve plotting.

Author: Adnan
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common import DEVICE, FIGURES_DIR


def _plot_curves(history: Dict[str, List[float]], name: str, path: Path) -> Path:
    """Plot training and validation loss/accuracy curves and save to path.

    Author: Adnan
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train loss")
    axes[0].plot(epochs, history["val_loss"], label="Val loss")
    axes[0].set_title(f"{name} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train acc")
    axes[1].plot(epochs, history["val_acc"], label="Val acc")
    axes[1].set_title(f"{name} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    name: str,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any] = None,
    patience: int = 5,
    out_dir: Path,
    figures_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train a model with cross-entropy loss, early stopping, and best-weight restore.

    Saves `{name}_history.json` to `out_dir` and `{name}_curves.png` to
    `figures_dir` (defaults to `FIGURES_DIR`, or `out_dir` if writing to scratch).

    Author: Adnan
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if figures_dir is None:
        figures_dir = out_dir if "scratch" in out_dir.parts else FIGURES_DIR
    else:
        figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    model.to(DEVICE)

    history: Dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "best_epoch": 0,
        "best_val_loss": float("inf"),
    }

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            batch_size = yb.size(0)
            tr_loss_sum += float(loss.item()) * batch_size
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())
            tr_total += batch_size

        train_loss = tr_loss_sum / max(tr_total, 1)
        train_acc = tr_correct / max(tr_total, 1)

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                logits = model(xb)
                loss = criterion(logits, yb)

                batch_size = yb.size(0)
                val_loss_sum += float(loss.item()) * batch_size
                val_correct += int((logits.argmax(dim=1) == yb).sum().item())
                val_total += batch_size

        val_loss = val_loss_sum / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"[{name}] Epoch {epoch}/{epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch
            history["best_val_loss"] = best_loss
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{name}] Early stopping at epoch {epoch} (best={history['best_epoch']})")
                break

    model.load_state_dict(best_state)

    history_path = out_dir / f"{name}_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    curves_path = figures_dir / f"{name}_curves.png"
    _plot_curves(history, name, curves_path)

    return history
