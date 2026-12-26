# Author: Adnan
"""Shared configuration, seeding, dataset loading, and DataLoader utilities.

Author: Adnan
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

SEED: int = 42
LETTERS: str = "ABCDEFGHIKLMNOPQRSTUVWXY"
NUM_CLASSES: int = 24
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT / "data"
RESULTS_DIR: Path = ROOT / "results"
FIGURES_DIR: Path = ROOT / "figures"
MODELS_DIR: Path = ROOT / "models"


def set_seed(seed: int = SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility.

    Author: Adnan
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    """Seed each DataLoader worker deterministically.

    Author: Adnan
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_csv(split: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load Sign Language MNIST images and remapped labels for 'train' or 'test'.

    Raw labels skip 9 (J), so labels greater than 9 are shifted down by 1
    to produce contiguous indices in [0, 23] matching LETTERS.

    Author: Adnan
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    path = DATA_DIR / f"sign_mnist_{split}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    if df.isna().any().any():
        raise ValueError(f"Missing values detected in {path}")

    raw_labels = df["label"].to_numpy(dtype=np.int64)
    y = np.where(raw_labels > 9, raw_labels - 1, raw_labels).astype(np.int64)
    pixels = df.drop(columns=["label"]).to_numpy(dtype=np.uint8)
    X = pixels.reshape(-1, 28, 28)
    return X, y


def load_split() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the fixed 80/20 stratified train/validation split (seed=42).

    Author: Adnan
    """
    X, y = load_csv("train")
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=SEED,
    )
    return X_train, y_train, X_val, y_val


class SignLanguageDataset(Dataset):
    """PyTorch Dataset returning float32 (1, 28, 28) images in [0, 1] and labels.

    Author: Adnan
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, transform=None) -> None:
        """Initialize dataset from uint8 images (N, 28, 28) and int64 labels.

        Author: Adnan
        """
        self.X = X
        self.y = y
        self.transform = transform

    def __len__(self) -> int:
        """Return number of samples in the dataset.

        Author: Adnan
        """
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Return a single (image_tensor, label) pair.

        Author: Adnan
        """
        img = torch.from_numpy(self.X[idx]).unsqueeze(0).float().div(255.0)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.y[idx])


def get_loaders(
    augment: bool = False,
    batch_size: int = 128,
) -> Tuple[DataLoader, DataLoader]:
    """Build deterministic training and validation DataLoaders.

    When augment=True, applies training-only augmentation (configured in A-04).
    Validation images are never augmented.

    Author: Adnan
    """
    set_seed(SEED)
    X_train, y_train, X_val, y_val = load_split()

    train_transform = None
    if augment:
        train_transform = transforms.RandomAffine(
            degrees=10,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1),
        )

    train_ds = SignLanguageDataset(X_train, y_train, transform=train_transform)
    val_ds = SignLanguageDataset(X_val, y_val, transform=None)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    return train_loader, val_loader
