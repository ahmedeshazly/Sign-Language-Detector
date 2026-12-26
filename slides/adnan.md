# Sign Language MNIST — Slides 1–6 (Adnan)

## Slide 1: Problem Statement
- Classify static American Sign Language (ASL) fingerspelling hand gestures from 28x28 grayscale images.
- 24 target classes (`A`–`Y` excluding `J` and `Z`) evaluated on a fixed 80/20 stratified validation split (`seed=42`).
- Compare classical baselines, a custom 3-block CNN (plain vs augmented), and pretrained ResNet18 transfer learning.
- Reserve the test set strictly for a single final evaluation in Turn 2 after both teammates freeze models.

**Figure:** `figures/eda_sample_grid.png`

**Speaker notes:**
Author: Adnan.
Introduce the goal: classifying static ASL letters accurately while keeping the evaluation protocol strict—validation only for model selection and no peeking at the test set until Turn 2.

---

## Slide 2: Dataset & Why J and Z Are Excluded
- Sign Language MNIST contains 27,455 training images and 7,172 raw test images of shape `28x28`, `uint8` (`0`–`255`).
- `J` and `Z` require **motion** to sign in ASL, so static single-frame images cannot represent them (`NUM_CLASSES=24`, raw label `>9` shifted down by 1).
- Exact duplicate check found **0** byte-identical copies within or across train, val, and test splits.
- Nearest-neighbor check: **10/10** random validation images matched their nearest training neighbor's class (e.g., `H` at normalized L2 `0.0873`, `E` at `0.1161`), confirming near-copy risk.

**Figure:** `figures/eda_class_counts.png`

**Speaker notes:**
Author: Adnan.
Highlight the distinction between exact leakage (none found) and near-duplicate leakage (very small L2 distances in pixel space because the dataset expands a small set of original hand photos). This explains why validation accuracy is near 100% and must be reported as a limitation.

---

## Slide 3: Preprocessing & Augmentation
- Fixed 80/20 stratified split (`random_state=42`): `21,964` train / `5,491` validation images, zero missing values.
- Pixel intensities normalized from `uint8` `[0, 255]` to `float32` `[0, 1]` with shape `(B, 1, 28, 28)` (train mean `159.30`, std `48.76`).
- Training-only augmentation: `RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1))`.
- No horizontal flips (flipping changes hand geometry/meaning); validation loader verified unchanged (`transform=None`).

**Figure:** `figures/augmentation_check.png`

**Speaker notes:**
Author: Adnan.
Explain why we use gentle affine jitter without horizontal flips and prove that validation images remain completely untouched during evaluation.

---

## Slide 4: Baselines & Simple CNN
- `logreg` (flattened `[0, 1]`, `max_iter=200`): val **0.9993** → test **0.6974** (macro F1 **0.6742**, **−30.18 pp**, 2,170 errors; `ConvergenceWarning`).
- `mlp` (`784-512-256-24`, ReLU, dropout `0.3`, Adam `1e-3`): val **0.9947** → test **0.7814** (macro F1 **0.7613**, **−21.33 pp**, 1,568 errors; best ep 23).
- `simple_cnn` (3 blocks 32/64/128, FC 128, dropout `0.5`, no aug): val **1.0000** → test **0.9824** (macro F1 **0.9830**, **−1.76 pp**, 126 errors).
- `simple_cnn_aug` (same architecture, augmented): val **1.0000** → test **0.9976** (macro F1 **0.9976**, **−0.24 pp**, 17 errors; best ep 18).

**Figure:** `figures/simple_cnn_aug_curves.png`

**Speaker notes:**
Author: Adnan.
Point out the dramatic validation-to-test drop on non-convolutional baselines (`logreg` −30.18 pp, `mlp` −21.33 pp), which directly confirms the near-duplicate risk flagged in Slide 2. Convolutional inductive bias keeps `simple_cnn` at 98.24% test accuracy, and training-only `RandomAffine` augmentation cuts its errors from 126 down to 17 (−86.5%).

---

## Slide 5: Transfer Learning (ResNet18)
- ImageNet-pretrained ResNet18; inside `forward`: resize `28x28` to `64x64`, repeat to 3 channels, apply ImageNet mean/std normalization.
- Trained with the augmented loader in two phases:
  - Phase 1 (head only, 5 epochs, `lr=1e-3`): reached **0.6281** val accuracy.
  - Phase 2 (all layers, `lr=1e-4`, patience 3): jumped to **0.9995** at epoch 1 and **1.0000** at best epoch 4 (early stopped at 7).
- Final: val **1.0000** → test **0.9993** (macro F1 **0.9994**, **−0.07 pp**, 5 errors; `E->M: 3`, `Y->S: 1`, `M->N: 1`).
- Checkpoint `models/transfer.pt` size is **42.76 MB** (under the 50 MB repo limit; ~9.7× larger than `deep_cnn.pt`).

**Figure:** `figures/transfer_curves.png`

**Speaker notes:**
Author: Adnan.
Explain why resizing and normalization live inside `forward()`—so every model shares the exact same `(B, 1, 28, 28)` input contract in `[0, 1]`. Full fine-tuning adapts the ImageNet features rapidly to grayscale hand silhouettes.

---

## Slide 6: Single-Factor Ablations (15 Epochs, Val Only)
- Base (`simple_cnn_aug`: aug=True, dropout=`0.5`, `lr=1e-3`): **1.000000** val acc (best ep 14).
- No augmentation (`aug=False`): **1.000000** (best ep 14; faster initial rise, higher memorization risk).
- Lower dropout: `dropout=0.25` -> **0.999818**, `dropout=0.0` -> **0.999636** (both slightly lower than `0.5`).
- Learning rate sensitivity: `lr=1e-2` -> **0.999454** (unstable, dipped to `0.6806` at ep 8); `lr=1e-4` -> **0.996176** (under-converged at ep 15).

**Figure:** `results/ablations/ablation_base_curves.png`

**Speaker notes:**
Author: Adnan.
Changing one hyperparameter at a time confirms `lr=1e-3` and `dropout=0.5` are well balanced. High learning rate (`1e-2`) introduces training instability, while `1e-4` needs more than 15 epochs to converge under augmentation.
