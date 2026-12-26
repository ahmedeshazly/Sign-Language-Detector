# Author: Adnan
"""Single-factor ablation study around simple_cnn_aug (15 epochs, validation only).

Author: Adnan
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.common import NUM_CLASSES, RESULTS_DIR, ROOT, SEED, get_loaders, load_split, set_seed
from src.metrics import evaluate_and_log
from src.simple_cnn import SimpleCNN, _predict_torch
from src.train_utils import fit

EXPERIMENTS: List[Dict[str, Any]] = [
    {"name": "base", "augment": True, "dropout": 0.5, "lr": 1e-3, "change": "none (simple_cnn_aug base)"},
    {"name": "no_aug", "augment": False, "dropout": 0.5, "lr": 1e-3, "change": "augment=False"},
    {"name": "dropout_0", "augment": True, "dropout": 0.0, "lr": 1e-3, "change": "dropout=0.0"},
    {"name": "dropout_025", "augment": True, "dropout": 0.25, "lr": 1e-3, "change": "dropout=0.25"},
    {"name": "lr_1e2", "augment": True, "dropout": 0.5, "lr": 1e-2, "change": "lr=1e-2"},
    {"name": "lr_1e4", "augment": True, "dropout": 0.5, "lr": 1e-4, "change": "lr=1e-4"},
]


def train(smoke: bool = False) -> pd.DataFrame:
    """Run all ablation experiments and write summary table to results/ablations/.

    Author: Adnan
    """
    out_dir = ROOT / "scratch" / "ablations" if smoke else RESULTS_DIR / "ablations"
    out_figs = out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _, _, X_val, y_val = load_split()
    if smoke:
        X_val, y_val = X_val[:256], y_val[:256]

    epochs = 1 if smoke else 15
    rows: List[Dict[str, Any]] = []

    for exp in EXPERIMENTS:
        set_seed(SEED)
        name = f"ablation_{exp['name']}"
        train_loader, val_loader = get_loaders(augment=exp["augment"], batch_size=128)
        if smoke:
            train_loader = DataLoader(
                Subset(train_loader.dataset, range(512)), batch_size=128, shuffle=False
            )
            val_loader = DataLoader(
                Subset(val_loader.dataset, range(256)), batch_size=128, shuffle=False
            )

        model = SimpleCNN(dropout=exp["dropout"], num_classes=NUM_CLASSES)
        optimizer = torch.optim.Adam(model.parameters(), lr=exp["lr"])
        history = fit(
            model,
            train_loader,
            val_loader,
            name=name,
            epochs=epochs,
            optimizer=optimizer,
            patience=epochs,
            out_dir=out_dir,
            figures_dir=out_figs,
        )

        preds = _predict_torch(model, X_val)
        rec = evaluate_and_log(
            name,
            y_val,
            preds,
            "val",
            {
                "change": exp["change"],
                "augment": exp["augment"],
                "dropout": exp["dropout"],
                "lr": exp["lr"],
                "epochs": epochs,
                "best_epoch": history["best_epoch"],
            },
            out_dir=out_dir,
        )
        rows.append(
            {
                "experiment": exp["name"],
                "change": exp["change"],
                "augment": exp["augment"],
                "dropout": exp["dropout"],
                "lr": exp["lr"],
                "epochs": epochs,
                "best_epoch": history["best_epoch"],
                "val_accuracy": round(float(rec["accuracy"]), 6),
                "val_macro_f1": round(float(rec["macro_f1"]), 6),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "summary.csv"
    md_path = out_dir / "summary.md"
    json_path = out_dir / "summary.json"
    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Ablation Summary (Validation Only, 15 Epochs)\n\n")
        headers = list(df.columns)
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for _, row in df.iterrows():
            f.write("| " + " | ".join(str(row[h]) for h in headers) + " |\n")

    print(df.to_string(index=False))
    return df


def main() -> None:
    """CLI entry point for ablations.

    Author: Adnan
    """
    parser = argparse.ArgumentParser(description="Run single-factor SimpleCNN ablations.")
    parser.add_argument("--smoke", action="store_true", help="Run a quick 1-epoch smoke test in scratch/.")
    args = parser.parse_args()
    train(smoke=args.smoke)


if __name__ == "__main__":
    main()
