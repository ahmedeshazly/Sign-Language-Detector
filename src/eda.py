# Author: Adnan
"""Exploratory data analysis and duplicate/leakage checks for Sign Language MNIST.

Author: Adnan
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common import (
    FIGURES_DIR,
    LETTERS,
    NUM_CLASSES,
    RESULTS_DIR,
    SEED,
    load_csv,
    load_split,
    set_seed,
)


def _image_hashes(X: np.ndarray) -> list[bytes]:
    """Return raw byte representation of each 28x28 uint8 image for exact matching.

    Author: Adnan
    """
    return [img.tobytes() for img in X]


def _plot_class_counts(
    y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray
) -> None:
    """Save bar chart of per-letter class counts across train, val, and test splits.

    Author: Adnan
    """
    idx = np.arange(NUM_CLASSES)
    width = 0.27
    tr_counts = np.bincount(y_train, minlength=NUM_CLASSES)
    val_counts = np.bincount(y_val, minlength=NUM_CLASSES)
    te_counts = np.bincount(y_test, minlength=NUM_CLASSES)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(idx - width, tr_counts, width, label="Train (80%)")
    ax.bar(idx, val_counts, width, label="Val (20%)")
    ax.bar(idx + width, te_counts, width, label="Test (raw)")
    ax.set_xticks(idx)
    ax.set_xticklabels(list(LETTERS))
    ax.set_xlabel("ASL Letter (no J or Z)")
    ax.set_ylabel("Count")
    ax.set_title("Sign Language MNIST Class Counts by Split")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_class_counts.png", dpi=150)
    plt.close(fig)


def _plot_sample_grid(X_train: np.ndarray, y_train: np.ndarray) -> None:
    """Save a 4x6 grid showing one training example per ASL letter.

    Author: Adnan
    """
    fig, axes = plt.subplots(4, 6, figsize=(10, 7))
    for cls, ax in enumerate(axes.flat):
        match_idxs = np.where(y_train == cls)[0]
        img = X_train[match_idxs[0]]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{LETTERS[cls]} ({cls})", fontsize=10)
        ax.axis("off")
    fig.suptitle("One Training Sample per Letter (No J or Z)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_sample_grid.png", dpi=150)
    plt.close(fig)


def _plot_pixel_hist(X_train: np.ndarray, X_val: np.ndarray) -> None:
    """Save pixel intensity distribution histogram for train and validation splits.

    Author: Adnan
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(X_train.ravel(), bins=64, range=(0, 255), density=True, alpha=0.6, label="Train")
    ax.hist(X_val.ravel(), bins=64, range=(0, 255), density=True, alpha=0.6, label="Val")
    ax.set_xlabel("Pixel intensity (0-255)")
    ax.set_ylabel("Density")
    ax.set_title("Pixel Intensity Distribution")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_pixel_hist.png", dpi=150)
    plt.close(fig)


def _plot_nearest_neighbors(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_samples: int = 10,
) -> list[Dict[str, Any]]:
    """For n_samples validation images, find nearest training image by L2 distance.

    Author: Adnan
    """
    rng = np.random.default_rng(SEED)
    val_indices = np.sort(rng.choice(len(X_val), size=n_samples, replace=False))
    X_tr_flat = X_train.reshape(len(X_train), -1).astype(np.float32) / 255.0
    X_v_flat = X_val[val_indices].reshape(n_samples, -1).astype(np.float32) / 255.0

    # Pairwise squared L2 distance: ||a||^2 + ||b||^2 - 2 a.b
    tr_norm = np.sum(X_tr_flat * X_tr_flat, axis=1)
    nn_records: list[Dict[str, Any]] = []

    fig, axes = plt.subplots(n_samples, 2, figsize=(5, 2.1 * n_samples))
    for row, (v_idx, v_vec) in enumerate(zip(val_indices, X_v_flat)):
        v_norm = float(np.sum(v_vec * v_vec))
        dists_sq = tr_norm + v_norm - 2.0 * (X_tr_flat @ v_vec)
        dists_sq = np.maximum(dists_sq, 0.0)
        best_tr = int(np.argmin(dists_sq))
        best_dist = float(np.sqrt(dists_sq[best_tr]))
        same_label = bool(y_val[v_idx] == y_train[best_tr])

        nn_records.append(
            {
                "val_index": int(v_idx),
                "val_label": LETTERS[int(y_val[v_idx])],
                "nearest_train_index": best_tr,
                "nearest_train_label": LETTERS[int(y_train[best_tr])],
                "same_label": same_label,
                "l2_distance_normalized": round(best_dist, 4),
            }
        )

        ax_v, ax_t = axes[row, 0], axes[row, 1]
        ax_v.imshow(X_val[v_idx], cmap="gray", vmin=0, vmax=255)
        ax_v.set_title(f"Val #{v_idx} ({LETTERS[int(y_val[v_idx])]})", fontsize=9)
        ax_v.axis("off")

        ax_t.imshow(X_train[best_tr], cmap="gray", vmin=0, vmax=255)
        ax_t.set_title(
            f"Train #{best_tr} ({LETTERS[int(y_train[best_tr])]}) d={best_dist:.3f}",
            fontsize=9,
        )
        ax_t.axis("off")

    fig.suptitle("Nearest Training Image for 10 Validation Samples (L2 in [0,1])", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(FIGURES_DIR / "eda_nearest_neighbors.png", dpi=150)
    plt.close(fig)
    return nn_records


def _duplicate_stats(
    X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray
) -> Tuple[Dict[str, int], bool]:
    """Compute exact pixel duplicates within and across splits.

    Author: Adnan
    """
    h_tr = _image_hashes(X_train)
    h_val = _image_hashes(X_val)
    h_te = _image_hashes(X_test)

    c_tr, c_val, c_te = Counter(h_tr), Counter(h_val), Counter(h_te)
    s_tr, s_val, s_te = set(c_tr), set(c_val), set(c_te)

    within_tr = sum(v - 1 for v in c_tr.values() if v > 1)
    within_val = sum(v - 1 for v in c_val.values() if v > 1)
    within_te = sum(v - 1 for v in c_te.values() if v > 1)

    tr_val_unique = len(s_tr & s_val)
    tr_te_unique = len(s_tr & s_te)
    val_te_unique = len(s_val & s_te)

    tr_val_rows = sum(c_val[h] for h in (s_tr & s_val))
    tr_te_rows = sum(c_te[h] for h in (s_tr & s_te))

    stats = {
        "train_total": len(X_train),
        "val_total": len(X_val),
        "test_total": len(X_test),
        "unique_in_train": len(s_tr),
        "unique_in_val": len(s_val),
        "unique_in_test": len(s_te),
        "exact_dups_within_train": within_tr,
        "exact_dups_within_val": within_val,
        "exact_dups_within_test": within_te,
        "exact_overlap_train_val_unique": tr_val_unique,
        "exact_overlap_train_val_rows": tr_val_rows,
        "exact_overlap_train_test_unique": tr_te_unique,
        "exact_overlap_train_test_rows": tr_te_rows,
        "exact_overlap_val_test_unique": val_te_unique,
    }
    has_exact_leakage = bool(tr_val_unique > 0 or tr_te_unique > 0 or val_te_unique > 0)
    return stats, has_exact_leakage


def run_eda() -> Dict[str, Any]:
    """Run all EDA checks, write figures to figures/, and save results/eda.json.

    Author: Adnan
    """
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val = load_split()
    X_test, y_test = load_csv("test")

    _plot_class_counts(y_train, y_val, y_test)
    _plot_sample_grid(X_train, y_train)
    _plot_pixel_hist(X_train, X_val)
    nn_records = _plot_nearest_neighbors(X_train, y_train, X_val, y_val, n_samples=10)
    dup_stats, exact_leak = _duplicate_stats(X_train, X_val, X_test)

    tr_counts = {LETTERS[i]: int(np.sum(y_train == i)) for i in range(NUM_CLASSES)}
    val_counts = {LETTERS[i]: int(np.sum(y_val == i)) for i in range(NUM_CLASSES)}
    te_counts = {LETTERS[i]: int(np.sum(y_test == i)) for i in range(NUM_CLASSES)}

    summary: Dict[str, Any] = {
        "seed": SEED,
        "letters": LETTERS,
        "shapes": {
            "train": list(X_train.shape),
            "val": list(X_val.shape),
            "test": list(X_test.shape),
        },
        "class_counts": {
            "train": tr_counts,
            "val": val_counts,
            "test": te_counts,
        },
        "pixel_stats": {
            "train": {
                "min": int(X_train.min()),
                "max": int(X_train.max()),
                "mean": round(float(X_train.mean()), 4),
                "std": round(float(X_train.std()), 4),
            },
            "val": {
                "min": int(X_val.min()),
                "max": int(X_val.max()),
                "mean": round(float(X_val.mean()), 4),
                "std": round(float(X_val.std()), 4),
            },
            "test": {
                "min": int(X_test.min()),
                "max": int(X_test.max()),
                "mean": round(float(X_test.mean()), 4),
                "std": round(float(X_test.std()), 4),
            },
        },
        "duplicates": dup_stats,
        "exact_leakage_detected": exact_leak,
        "nearest_neighbors_val_to_train": nn_records,
    }

    out_path = RESULTS_DIR / "eda.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved {out_path}")
    print("Pixel stats (train):", summary["pixel_stats"]["train"])
    print("Duplicates:", json.dumps(dup_stats, indent=2))
    print("Exact leakage detected:", exact_leak)
    print("Nearest-neighbor val->train L2 distances (normalized [0,1]):")
    for r in nn_records:
        print(
            f"  val #{r['val_index']} ({r['val_label']}) -> "
            f"train #{r['nearest_train_index']} ({r['nearest_train_label']}) "
            f"d={r['l2_distance_normalized']:.4f} same={r['same_label']}"
        )
    return summary


if __name__ == "__main__":
    run_eda()
