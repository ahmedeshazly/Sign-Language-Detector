# Author: Adnan
"""Transfer learning with ImageNet-pretrained ResNet18 (two-phase fine-tuning).

Author: Adnan
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.models import ResNet18_Weights, resnet18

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


class ResNet18Transfer(nn.Module):
    """ResNet18 wrapper that resizes (B,1,28,28)->(B,3,64,64) and normalizes inside forward.

    Author: Adnan
    """

    def __init__(self, pretrained: bool = True, num_classes: int = NUM_CLASSES) -> None:
        """Initialize ResNet18 backbone and replace classification head.

        Author: Adnan
        """
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on (B, 1, 28, 28) tensors in [0, 1].

        Author: Adnan
        """
        x = F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        return self.backbone(x)


def _predict_torch(model: nn.Module, images_uint8: np.ndarray, batch_size: int = 128) -> np.ndarray:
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


def load(name: str = "transfer", models_dir: Path = MODELS_DIR) -> Callable[[np.ndarray], np.ndarray]:
    """Load saved ResNet18 transfer checkpoint and return predict(images_uint8).

    Author: Adnan
    """
    if name != "transfer":
        raise ValueError(f"Unknown transfer model: {name!r}")
    model = ResNet18Transfer(pretrained=False, num_classes=NUM_CLASSES)
    state = torch.load(Path(models_dir) / "transfer.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)

    def predict(images_uint8: np.ndarray) -> np.ndarray:
        """Predict labels 0-23 using saved ResNet18Transfer model.

        Author: Adnan
        """
        return _predict_torch(model, images_uint8)

    return predict


def train(smoke: bool = False) -> None:
    """Run two-phase ResNet18 transfer learning (head-only then full fine-tuning).

    Author: Adnan
    """
    set_seed(SEED)
    out_results = ROOT / "scratch" / "transfer" if smoke else RESULTS_DIR
    out_models = ROOT / "scratch" / "transfer" / "models" if smoke else MODELS_DIR
    out_figs = ROOT / "scratch" / "transfer" if smoke else FIGURES_DIR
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

    model = ResNet18Transfer(pretrained=True, num_classes=NUM_CLASSES)

    # Phase 1: train classification head only
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.backbone.fc.parameters():
        p.requires_grad = True

    p1_epochs = 1 if smoke else 5
    opt1 = torch.optim.Adam(model.backbone.fc.parameters(), lr=1e-3)
    h1 = fit(
        model,
        train_loader,
        val_loader,
        name="transfer_phase1",
        epochs=p1_epochs,
        optimizer=opt1,
        patience=5,
        out_dir=out_results,
        figures_dir=out_figs,
    )

    # Phase 2: unfreeze all layers
    for p in model.backbone.parameters():
        p.requires_grad = True

    p2_epochs = 1 if smoke else 10
    opt2 = torch.optim.Adam(model.backbone.parameters(), lr=1e-4)
    h2 = fit(
        model,
        train_loader,
        val_loader,
        name="transfer",
        epochs=p2_epochs,
        optimizer=opt2,
        patience=3,
        out_dir=out_results,
        figures_dir=out_figs,
    )

    ckpt_path = out_models / "transfer.pt"
    torch.save(model.state_dict(), ckpt_path)
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    preds = _predict_torch(model, X_val)
    rec = evaluate_and_log(
        "transfer",
        y_val,
        preds,
        "val",
        {
            "backbone": "resnet18_imagenet",
            "input_resize": 64,
            "augment": True,
            "phase1_epochs": p1_epochs,
            "phase1_lr": 1e-3,
            "phase1_best_epoch": h1["best_epoch"],
            "phase2_epochs_max": p2_epochs,
            "phase2_lr": 1e-4,
            "phase2_best_epoch": h2["best_epoch"],
            "phase2_patience": 3,
            "checkpoint_mb": round(size_mb, 2),
        },
        out_dir=out_results,
    )
    plot_confusion(
        np.array(rec["confusion_matrix"]),
        "ResNet18 Transfer - Validation Confusion Matrix",
        out_figs / "transfer_val_cm.png",
    )

    print(
        f"[transfer] val accuracy={rec['accuracy']:.4f} "
        f"macro_f1={rec['macro_f1']:.4f} checkpoint={size_mb:.2f} MB"
    )
    if not smoke:
        simple_path = RESULTS_DIR / "simple_cnn_aug_val.json"
        if simple_path.exists():
            with open(simple_path, "r", encoding="utf-8") as f:
                s_rec = json.load(f)
            print(
                f"[comparison] simple_cnn_aug val_acc={s_rec['accuracy']:.4f} "
                f"vs transfer val_acc={rec['accuracy']:.4f}"
            )


def main() -> None:
    """CLI entry point for ResNet18 transfer learning.

    Author: Adnan
    """
    parser = argparse.ArgumentParser(description="Train ImageNet ResNet18 transfer model.")
    parser.add_argument("--smoke", action="store_true", help="Run a quick 1-epoch smoke test in scratch/.")
    args = parser.parse_args()
    train(smoke=args.smoke)


if __name__ == "__main__":
    main()
