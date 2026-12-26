# Author: Adnan
"""Evaluation logging, confusion matrix plotting, and results summary builders.

Author: Adnan
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.common import LETTERS, NUM_CLASSES, RESULTS_DIR, SEED


def evaluate_and_log(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split: str,
    config: Dict[str, Any],
    out_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """Compute classification metrics, save JSON to out_dir, and return the record.

    Author: Adnan
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(NUM_CLASSES))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    record: Dict[str, Any] = {
        "model": name,
        "split": split,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_precision": {
            LETTERS[i]: float(precision[i]) for i in labels
        },
        "per_class_recall": {
            LETTERS[i]: float(recall[i]) for i in labels
        },
        "confusion_matrix": cm.tolist(),
        "config": config,
        "seed": SEED,
    }

    out_path = out_dir / f"{name}_{split}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    return record


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> Path:
    """Plot a 24x24 confusion matrix labeled with ASL letters and save to path.

    Author: Adnan
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(cm)
    tick_labels = list(LETTERS)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title)
    ax.set_xlabel("Predicted letter")
    ax.set_ylabel("True letter")
    ax.set_xticks(range(len(tick_labels)))
    ax.set_yticks(range(len(tick_labels)))
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.set_yticklabels(tick_labels, fontsize=8)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(int(val)),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if val > thresh else "black",
                )

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_results_table(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Aggregate metric JSON files into summary.csv and summary.md.

    Author: Adnan
    """
    results_dir = Path(results_dir)
    rows: List[Dict[str, Any]] = []

    for json_path in sorted(results_dir.glob("*.json")):
        if json_path.name.endswith("_history.json") or json_path.name == "eda.json":
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not {"model", "split", "accuracy", "macro_f1"}.issubset(data.keys()):
            continue
        rows.append(
            {
                "model": data["model"],
                "split": data["split"],
                "accuracy": round(float(data["accuracy"]), 6),
                "macro_f1": round(float(data["macro_f1"]), 6),
                "seed": data.get("seed", SEED),
                "file": json_path.name,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["split", "accuracy"], ascending=[True, False]).reset_index(
            drop=True
        )

    csv_path = results_dir / "summary.csv"
    md_path = results_dir / "summary.md"
    df.to_csv(csv_path, index=False)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Results Summary\n\n")
        if df.empty:
            f.write("_No evaluation JSON files found._\n")
        else:
            headers = list(df.columns)
            f.write("| " + " | ".join(headers) + " |\n")
            f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
            for _, row in df.iterrows():
                vals = [str(row[h]) for h in headers]
                f.write("| " + " | ".join(vals) + " |\n")

    return df
