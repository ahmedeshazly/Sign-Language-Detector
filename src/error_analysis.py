# Author: Ahmed
"""Error analysis for deep_cnn on the held-out test set.

Identifies the five most confused off-diagonal pairs from the real confusion
matrix, plots misclassified examples, and reports counts for M/N, R/U, and G/H.

Author: Ahmed
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common import FIGURES_DIR, LETTERS, NUM_CLASSES, RESULTS_DIR, load_csv

FOCUS_PAIRS: List[Tuple[str, str]] = [("M", "N"), ("R", "U"), ("G", "H")]


def _symmetric_count(cm: np.ndarray, a: str, b: str) -> Dict[str, Any]:
    """Return directed and combined confusion counts for a pair of letters.

    Author: Ahmed
    """
    ia, ib = LETTERS.index(a), LETTERS.index(b)
    ab = int(cm[ia, ib])
    ba = int(cm[ib, ia])
    return {
        "pair": f"{a}/{b}",
        f"{a}_as_{b}": ab,
        f"{b}_as_{a}": ba,
        "total": ab + ba,
    }


def run_error_analysis() -> Dict[str, Any]:
    """Analyze deep_cnn test mistakes and save JSON + example grid figure.

    Author: Ahmed
    """
    res_path = RESULTS_DIR / "deep_cnn_test.json"
    pred_path = RESULTS_DIR / "predictions" / "deep_cnn_test.npy"
    if not res_path.exists() or not pred_path.exists():
        raise FileNotFoundError(
            "deep_cnn test outputs not found. Run `python -m src.evaluate_final --run-test` first."
        )

    with open(res_path, "r", encoding="utf-8") as f:
        rec = json.load(f)
    cm = np.asarray(rec["confusion_matrix"], dtype=np.int64)
    y_pred = np.load(pred_path)
    X_test, y_test = load_csv("test")

    total_errors = int(np.sum(y_pred != y_test))
    n_test = int(len(y_test))

    # Top 5 directed off-diagonal confusions (true -> pred)
    off_diag = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                off_diag.append((int(cm[i, j]), i, j))
    off_diag.sort(key=lambda t: t[0], reverse=True)
    top5_directed = [
        {
            "true": LETTERS[i],
            "pred": LETTERS[j],
            "count": cnt,
        }
        for cnt, i, j in off_diag[:5]
    ]

    # Top 5 undirected pairs (i < j)
    undirected = []
    for i in range(NUM_CLASSES):
        for j in range(i + 1, NUM_CLASSES):
            tot = int(cm[i, j] + cm[j, i])
            if tot > 0:
                undirected.append((tot, i, j, int(cm[i, j]), int(cm[j, i])))
    undirected.sort(key=lambda t: t[0], reverse=True)
    top5_undirected = [
        {
            "pair": f"{LETTERS[i]}/{LETTERS[j]}",
            "total": tot,
            f"{LETTERS[i]}_as_{LETTERS[j]}": ij,
            f"{LETTERS[j]}_as_{LETTERS[i]}": ji,
        }
        for tot, i, j, ij, ji in undirected[:5]
    ]

    focus = [_symmetric_count(cm, a, b) for a, b in FOCUS_PAIRS]

    # Plot up to 4 misclassified examples per top-5 directed pair
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    n_rows = max(len(top5_directed), 1)
    n_cols = 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.3 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, item in enumerate(top5_directed):
        ti = LETTERS.index(item["true"])
        pi = LETTERS.index(item["pred"])
        idxs = np.where((y_test == ti) & (y_pred == pi))[0]
        for col in range(n_cols):
            ax = axes[row, col]
            if col < len(idxs):
                idx = idxs[col]
                ax.imshow(X_test[idx], cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"T:{item['true']} P:{item['pred']} (#{idx})", fontsize=8)
            ax.axis("off")

    fig.suptitle(
        f"Deep CNN Top-5 Confused Pairs on Test ({total_errors}/{n_test} errors)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = FIGURES_DIR / "error_analysis_examples.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = {
        "model": "deep_cnn",
        "split": "test",
        "test_samples": n_test,
        "total_errors": total_errors,
        "accuracy": float(rec["accuracy"]),
        "top5_directed_confusions": top5_directed,
        "top5_undirected_pairs": top5_undirected,
        "focus_pairs_MN_RU_GH": focus,
        "figure": str(fig_path.name),
    }

    out_path = RESULTS_DIR / "error_analysis.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[error_analysis] {total_errors}/{n_test} errors (acc={rec['accuracy']:.6f})")
    print("[error_analysis] Top-5 directed confusions (true -> pred):")
    for item in top5_directed:
        print(f"  {item['true']} -> {item['pred']}: {item['count']}")
    print("[error_analysis] Focus pairs (M/N, R/U, G/H):")
    for fp in focus:
        print(f"  {fp}")
    print(f"[error_analysis] Saved {out_path} and {fig_path}")
    return summary


if __name__ == "__main__":
    run_error_analysis()
