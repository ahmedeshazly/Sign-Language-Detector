# Sign Language Detector (Sign Language MNIST)

24-class American Sign Language (ASL) fingerspelling classifier (`A`–`Y`, excluding motion letters `J` and `Z`) built in PyTorch and scikit-learn.

## Team & Ownership
- **Adnan (Person A)** — Turn 1: setup, data, metrics, training loop, EDA, augmentation, baselines (`logreg`, `mlp`), `simple_cnn` / `simple_cnn_aug`, `transfer` (ResNet18), ablations, slides 1–6. Turn 3: closing review.
- **Ahmed (Person B, repo owner)** — Turn 2: `deep_cnn`, final test evaluation (`--run-test`), error analysis, Grad-CAM, robustness, slides 7–12.

## Setup
```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```
Place `sign_mnist_train.csv.gz` and `sign_mnist_test.csv.gz` in `data/` (already committed).

## Usage (from repo root)
```powershell
# Quick smoke test (writes only to scratch/)
.venv\Scripts\python run_all.py --smoke

# Full Turn 1 pipeline (A-03 to A-08 + summary table; NO test evaluation)
.venv\Scripts\python run_all.py

# Individual modules
.venv\Scripts\python -m src.eda
.venv\Scripts\python -m src.baselines [--smoke]
.venv\Scripts\python -m src.simple_cnn [--smoke]
.venv\Scripts\python -m src.transfer [--smoke]
.venv\Scripts\python -m src.ablations [--smoke]
```

## Key Rules
- Deterministic `SEED=42`, 80/20 stratified train/val split (`21,964` / `5,491`).
- No horizontal flips; augmentation on training data only.
- Test set is untouched until Turn 2 final evaluation (`--run-test`) after models are frozen.
- See `AGENTS.md` for full team rules and code contracts.
