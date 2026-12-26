# Author: Adnan
"""Baseline models: Logistic Regression and MLP (784-512-256-24).

Author: Adnan
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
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


class MLP(nn.Module):
    """Feed-forward MLP: 784 -> 512 -> 256 -> 24 with ReLU and dropout.

    Author: Adnan
    """

    def __init__(self, dropout: float = 0.3, num_classes: int = NUM_CLASSES) -> None:
        """Initialize MLP layers.

        Author: Adnan
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on (B, 1, 28, 28) tensors in [0, 1].

        Author: Adnan
        """
        return self.net(x)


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
            logits = model(xb)
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds).astype(np.int64)


def load(name: str, models_dir: Path = MODELS_DIR) -> Callable[[np.ndarray], np.ndarray]:
    """Load saved baseline checkpoint ('logreg' or 'mlp') and return predict(images_uint8).

    Author: Adnan
    """
    models_dir = Path(models_dir)
    if name == "logreg":
        clf = joblib.load(models_dir / "logreg.joblib")

        def predict_logreg(images_uint8: np.ndarray) -> np.ndarray:
            """Predict labels 0-23 using saved LogisticRegression model.

            Author: Adnan
            """
            arr = np.asarray(images_uint8, dtype=np.float32) / 255.0
            flat = arr.reshape(len(arr), -1)
            return clf.predict(flat).astype(np.int64)

        return predict_logreg

    if name == "mlp":
        model = MLP(dropout=0.3, num_classes=NUM_CLASSES)
        state = torch.load(models_dir / "mlp.pt", map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)

        def predict_mlp(images_uint8: np.ndarray) -> np.ndarray:
            """Predict labels 0-23 using saved MLP model.

            Author: Adnan
            """
            return _predict_torch(model, images_uint8)

        return predict_mlp

    raise ValueError(f"Unknown baseline model: {name!r}")


def train(smoke: bool = False) -> None:
    """Train Logistic Regression and MLP baselines and log validation metrics.

    Author: Adnan
    """
    set_seed(SEED)
    out_results = ROOT / "scratch" / "baselines" if smoke else RESULTS_DIR
    out_models = ROOT / "scratch" / "baselines" / "models" if smoke else MODELS_DIR
    out_figs = ROOT / "scratch" / "baselines" if smoke else FIGURES_DIR
    out_results.mkdir(parents=True, exist_ok=True)
    out_models.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val = load_split()
    if smoke:
        X_train, y_train = X_train[:512], y_train[:512]
        X_val, y_val = X_val[:256], y_val[:256]

    # 1. Logistic Regression
    X_tr_flat = X_train.reshape(len(X_train), -1).astype(np.float32) / 255.0
    X_v_flat = X_val.reshape(len(X_val), -1).astype(np.float32) / 255.0
    max_iter = 20 if smoke else 200
    clf = LogisticRegression(max_iter=max_iter, random_state=SEED)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X_tr_flat, y_train)
    conv_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    if conv_warnings:
        print(f"[logreg] ConvergenceWarning ({len(conv_warnings)}): {conv_warnings[0]}")
    else:
        print("[logreg] Converged with no warnings.")

    logreg_path = out_models / "logreg.joblib"
    joblib.dump(clf, logreg_path)
    logreg_preds = clf.predict(X_v_flat).astype(np.int64)
    logreg_rec = evaluate_and_log(
        "logreg",
        y_val,
        logreg_preds,
        "val",
        {
            "max_iter": max_iter,
            "convergence_warnings": conv_warnings,
            "augment": False,
        },
        out_dir=out_results,
    )
    plot_confusion(
        np.array(logreg_rec["confusion_matrix"]),
        "Logistic Regression - Validation Confusion Matrix",
        out_figs / "logreg_val_cm.png",
    )
    print(f"[logreg] val accuracy={logreg_rec['accuracy']:.4f} macro_f1={logreg_rec['macro_f1']:.4f}")

    # 2. MLP (784-512-256-24)
    set_seed(SEED)
    train_loader, val_loader = get_loaders(augment=False, batch_size=128)
    if smoke:
        train_loader = DataLoader(Subset(train_loader.dataset, range(512)), batch_size=128, shuffle=False)
        val_loader = DataLoader(Subset(val_loader.dataset, range(256)), batch_size=128, shuffle=False)

    mlp = MLP(dropout=0.3, num_classes=NUM_CLASSES)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    epochs = 1 if smoke else 30
    history = fit(
        mlp,
        train_loader,
        val_loader,
        name="mlp",
        epochs=epochs,
        optimizer=optimizer,
        patience=5,
        out_dir=out_results,
        figures_dir=out_figs,
    )
    mlp_path = out_models / "mlp.pt"
    torch.save(mlp.state_dict(), mlp_path)

    mlp_preds = _predict_torch(mlp, X_val)
    mlp_rec = evaluate_and_log(
        "mlp",
        y_val,
        mlp_preds,
        "val",
        {
            "architecture": "784-512-256-24",
            "dropout": 0.3,
            "lr": 1e-3,
            "epochs_max": epochs,
            "best_epoch": history["best_epoch"],
            "patience": 5,
            "augment": False,
        },
        out_dir=out_results,
    )
    plot_confusion(
        np.array(mlp_rec["confusion_matrix"]),
        "MLP - Validation Confusion Matrix",
        out_figs / "mlp_val_cm.png",
    )
    print(f"[mlp] val accuracy={mlp_rec['accuracy']:.4f} macro_f1={mlp_rec['macro_f1']:.4f}")


def main() -> None:
    """CLI entry point for baseline training.

    Author: Adnan
    """
    parser = argparse.ArgumentParser(description="Train LogReg and MLP baselines.")
    parser.add_argument("--smoke", action="store_true", help="Run a quick 1-epoch smoke test in scratch/.")
    args = parser.parse_args()
    train(smoke=args.smoke)


if __name__ == "__main__":
    main()
