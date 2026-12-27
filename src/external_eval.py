# Author: Ahmed
"""Evaluate all six frozen Sign Language MNIST models on the external ASL Alphabet Test set.

Author: Ahmed
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np

from src.common import FIGURES_DIR, LETTERS, MODELS_DIR, RESULTS_DIR, SEED, set_seed
from src.evaluate_final import ALL_MODELS, CHECKPOINT_PATHS, _load_model
from src.external_data import EXTERNAL_DIR, load_external
from src.metrics import build_results_table, evaluate_and_log, plot_confusion


def run_external_eval(
    external_dir: Path = EXTERNAL_DIR,
    models_dir: Path = MODELS_DIR,
    out_results: Path = RESULTS_DIR / "paper",
    out_figs: Path = FIGURES_DIR / "paper",
) -> Dict[str, dict]:
    """Load all six frozen models and evaluate them on the external 720-image test set.

    Author: Ahmed
    """
    set_seed(SEED)
    out_results = Path(out_results)
    out_figs = Path(out_figs)
    out_results.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    X_ext, y_ext = load_external(external_dir)
    print(f"[external_eval] Loaded external dataset: {len(y_ext)} images across {len(LETTERS)} classes")

    records: Dict[str, dict] = {}
    for name in ALL_MODELS:
        predict = _load_model(name, models_dir=models_dir)
        y_pred = predict(X_ext).astype(np.int64)

        rec = evaluate_and_log(
            name,
            y_ext,
            y_pred,
            "external",
            {
                "checkpoint": CHECKPOINT_PATHS[name],
                "dataset": "danrasband/asl-alphabet-test (24 static letters)",
                "num_samples": int(len(y_ext)),
                "preprocessing": "grayscale, center-crop square, BOX/area resize 28x28, uint8",
            },
            out_dir=out_results,
        )
        plot_confusion(
            np.array(rec["confusion_matrix"]),
            f"{name} - External Test Confusion Matrix (n={len(y_ext)})",
            out_figs / f"{name}_external_cm.png",
        )
        recalls = rec["per_class_recall"]
        worst_letter = min(recalls, key=recalls.get)
        best_letter = max(recalls, key=recalls.get)
        print(
            f"[external_eval] {name:15s} acc={rec['accuracy']:.6f} macro_f1={rec['macro_f1']:.6f} "
            f"best_recall={best_letter}({recalls[best_letter]:.2f}) "
            f"worst_recall={worst_letter}({recalls[worst_letter]:.2f})"
        )
        records[name] = rec

    build_results_table(out_results)
    return records


def main() -> None:
    """CLI entry point for external dataset evaluation.

    Author: Ahmed
    """
    parser = argparse.ArgumentParser(description="Evaluate 6 frozen models on external ASL test set.")
    parser.add_argument("--data-dir", type=Path, default=EXTERNAL_DIR)
    args = parser.parse_args()
    run_external_eval(external_dir=args.data_dir)


if __name__ == "__main__":
    main()
