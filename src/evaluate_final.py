# Author: Ahmed
"""Final evaluation script for all six Sign Language MNIST models.

Refuses to touch the test set without --run-test, if any checkpoint is missing,
or if test results already exist (unless --force is explicitly passed).
Supports --dry-run-val to verify the full pipeline on validation data in scratch/.

Author: Ahmed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

from src import baselines, deep_cnn, simple_cnn, transfer
from src.common import (
    FIGURES_DIR,
    LETTERS,
    MODELS_DIR,
    RESULTS_DIR,
    ROOT,
    SEED,
    load_csv,
    load_split,
    set_seed,
)
from src.metrics import build_results_table, evaluate_and_log, plot_confusion

ALL_MODELS: List[str] = [
    "logreg",
    "mlp",
    "simple_cnn",
    "simple_cnn_aug",
    "transfer",
    "deep_cnn",
]

CHECKPOINT_PATHS: Dict[str, str] = {
    "logreg": "logreg.joblib",
    "mlp": "mlp.pt",
    "simple_cnn": "simple_cnn.pt",
    "simple_cnn_aug": "simple_cnn_aug.pt",
    "transfer": "transfer.pt",
    "deep_cnn": "deep_cnn.pt",
}


def _load_model(name: str, models_dir: Path = MODELS_DIR) -> Callable[[np.ndarray], np.ndarray]:
    """Dispatch checkpoint loading to the owning model module.

    Author: Ahmed
    """
    if name in ("logreg", "mlp"):
        return baselines.load(name, models_dir=models_dir)
    if name in ("simple_cnn", "simple_cnn_aug"):
        return simple_cnn.load(name, models_dir=models_dir)
    if name == "transfer":
        return transfer.load(name, models_dir=models_dir)
    if name == "deep_cnn":
        return deep_cnn.load(name, models_dir=models_dir)
    raise ValueError(f"Unknown model name: {name!r}")


def _check_checkpoints(models_dir: Path = MODELS_DIR) -> List[str]:
    """Return list of missing checkpoint filenames.

    Author: Ahmed
    """
    missing = []
    for name in ALL_MODELS:
        ckpt = Path(models_dir) / CHECKPOINT_PATHS[name]
        if not ckpt.exists():
            missing.append(str(ckpt))
    return missing


def _existing_test_results(results_dir: Path = RESULTS_DIR) -> List[str]:
    """Return list of existing *_test.json files.

    Author: Ahmed
    """
    existing = []
    for name in ALL_MODELS:
        path = Path(results_dir) / f"{name}_test.json"
        if path.exists():
            existing.append(str(path))
    return existing


def run_evaluation(
    *,
    run_test: bool = False,
    dry_run_val: bool = False,
    force: bool = False,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, dict]:
    """Evaluate all six models on either validation (dry run) or test (once).

    Author: Ahmed
    """
    set_seed(SEED)
    models_dir = Path(models_dir)

    if dry_run_val:
        split = "val"
        out_results = ROOT / "scratch" / "eval_dry_run"
        out_preds = out_results / "predictions"
        out_figs = out_results / "figures"
        _, _, X_eval, y_eval = load_split()
        print(f"[evaluate_final] DRY RUN on validation ({len(y_eval)} samples) -> {out_results}")
    else:
        if not run_test:
            print(
                "[evaluate_final] REFUSED: pass --run-test for the single final test evaluation "
                "(or --dry-run-val to test on validation data in scratch/).",
                file=sys.stderr,
            )
            sys.exit(2)

        missing = _check_checkpoints(models_dir)
        if missing:
            print(
                "[evaluate_final] REFUSED: missing checkpoint(s):\n  " + "\n  ".join(missing),
                file=sys.stderr,
            )
            sys.exit(2)

        existing = _existing_test_results(RESULTS_DIR)
        if existing and not force:
            print(
                "[evaluate_final] REFUSED: test results already exist (pass --force only if both "
                "teammates agree):\n  " + "\n  ".join(existing),
                file=sys.stderr,
            )
            sys.exit(2)

        split = "test"
        out_results = RESULTS_DIR
        out_preds = RESULTS_DIR / "predictions"
        out_figs = FIGURES_DIR
        X_eval, y_eval = load_csv("test")
        print(f"[evaluate_final] FINAL TEST EVALUATION ({len(y_eval)} samples)")

    missing = _check_checkpoints(models_dir)
    if missing:
        print(
            "[evaluate_final] REFUSED: missing checkpoint(s):\n  " + "\n  ".join(missing),
            file=sys.stderr,
        )
        sys.exit(2)

    out_results.mkdir(parents=True, exist_ok=True)
    out_preds.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    records: Dict[str, dict] = {}
    for name in ALL_MODELS:
        predict = _load_model(name, models_dir=models_dir)
        y_pred = predict(X_eval).astype(np.int64)
        np.save(out_preds / f"{name}_{split}.npy", y_pred)

        rec = evaluate_and_log(
            name,
            y_eval,
            y_pred,
            split,
            {
                "checkpoint": CHECKPOINT_PATHS[name],
                "dry_run": dry_run_val,
                "num_samples": int(len(y_eval)),
                "letters": LETTERS,
            },
            out_dir=out_results,
        )
        records[name] = rec
        print(
            f"  [{name:14s}] {split} accuracy={rec['accuracy']:.6f} macro_f1={rec['macro_f1']:.6f}"
        )

    # Save confusion matrices for the top 3 models on this split
    ranked = sorted(records.items(), key=lambda kv: kv[1]["accuracy"], reverse=True)
    for name, rec in ranked[:3]:
        plot_confusion(
            np.array(rec["confusion_matrix"]),
            f"{name} - {split.upper()} Confusion Matrix (acc={rec['accuracy']:.4f})",
            out_figs / f"{name}_{split}_cm.png",
        )

    if dry_run_val:
        with open(out_results / "dry_run_summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]} for k, v in ranked},
                f,
                indent=2,
            )
        print(f"[evaluate_final] Dry run complete. Outputs written to {out_results}")
    else:
        build_results_table(RESULTS_DIR)
        print("[evaluate_final] Updated results/summary.csv and results/summary.md")

    return records


def main() -> None:
    """CLI entry point for final evaluation.

    Author: Ahmed
    """
    parser = argparse.ArgumentParser(description="Evaluate all six Sign Language MNIST models.")
    parser.add_argument(
        "--run-test",
        action="store_true",
        help="Run the single frozen evaluation on the held-out test set.",
    )
    parser.add_argument(
        "--dry-run-val",
        action="store_true",
        help="Dry run on validation data, writing outputs only to scratch/eval_dry_run/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing test results (use only when both teammates agree).",
    )
    args = parser.parse_args()
    run_evaluation(run_test=args.run_test, dry_run_val=args.dry_run_val, force=args.force)


if __name__ == "__main__":
    main()
