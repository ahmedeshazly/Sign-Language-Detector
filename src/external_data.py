# Author: Ahmed
"""Loader and fixed preprocessing for Dan Rasband's ASL Alphabet Test dataset.

Author: Ahmed
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.common import DATA_DIR, FIGURES_DIR, LETTERS

EXTERNAL_DIR: Path = DATA_DIR / "external"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def preprocess_image(path: Path, size: int = 28) -> np.ndarray:
    """Load an image, convert to grayscale, center-crop square, and area-resize to 28x28 uint8.

    Author: Ahmed
    """
    with Image.open(path) as im:
        gray = im.convert("L")
        w, h = gray.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        cropped = gray.crop((left, top, left + side, top + side))
        # Pillow's BOX resampling performs area-averaging when downsampling (equivalent to INTER_AREA).
        resized = cropped.resize((size, size), resample=Image.Resampling.BOX)
        return np.asarray(resized, dtype=np.uint8)


def load_external(external_dir: Path = EXTERNAL_DIR) -> Tuple[np.ndarray, np.ndarray]:
    """Load the 24 static ASL letter classes (no J, Z, or non-letter classes) as (X, y).

    Returns:
        X: uint8 array of shape (N, 28, 28)
        y: int64 array of shape (N,) with indices 0..23 matching LETTERS

    Author: Ahmed
    """
    external_dir = Path(external_dir)
    if not external_dir.exists():
        raise FileNotFoundError(f"External dataset directory not found: {external_dir}")

    images: list[np.ndarray] = []
    labels: list[int] = []

    for label_idx, letter in enumerate(LETTERS):
        class_dir = external_dir / letter
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing letter directory: {class_dir}")
        files = sorted(
            p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for img_path in files:
            images.append(preprocess_image(img_path, size=28))
            labels.append(label_idx)

    X = np.stack(images, axis=0).astype(np.uint8)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


def save_sample_grid(
    X: np.ndarray,
    y: np.ndarray,
    out_path: Path = FIGURES_DIR / "paper" / "external_sample_grid.png",
) -> Path:
    """Save a 4x6 grid showing one preprocessed 28x28 sample per ASL letter.

    Author: Ahmed
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 6, figsize=(10, 7))
    for idx, ax in enumerate(axes.flat):
        match = np.where(y == idx)[0]
        if len(match) > 0:
            ax.imshow(X[match[0]], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{LETTERS[idx]} (n={len(match)})", fontsize=10)
        ax.axis("off")

    fig.suptitle("External Dataset (ASL Alphabet Test) — Preprocessed 28x28 Samples", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    """Load external dataset, print summary counts, and save sample grid.

    Author: Ahmed
    """
    parser = argparse.ArgumentParser(description="Preprocess and inspect external ASL dataset.")
    parser.add_argument("--data-dir", type=Path, default=EXTERNAL_DIR)
    args = parser.parse_args()

    X, y = load_external(args.data_dir)
    counts = {LETTERS[i]: int((y == i).sum()) for i in range(len(LETTERS))}
    grid_path = save_sample_grid(X, y)
    print(f"Loaded {len(X)} images, shape={X.shape}, dtype={X.dtype}, range=[{X.min()}, {X.max()}]")
    print(f"Per-class counts (min={min(counts.values())}, max={max(counts.values())}): {counts}")
    print(f"Saved sample grid: {grid_path}")


if __name__ == "__main__":
    main()
