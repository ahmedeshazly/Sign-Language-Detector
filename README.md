# Sign Language Detector (Sign Language MNIST)

24-class American Sign Language (ASL) fingerspelling classifier (`A`–`Y`, excluding motion letters `J` and `Z`) built in PyTorch and scikit-learn.

## Team & Ownership
- **Adnan** — Turn 1: setup, data, metrics, training loop, EDA, augmentation, baselines (`logreg`, `mlp`), `simple_cnn` / `simple_cnn_aug`, `transfer` (ResNet18), ablations, slides 1–6. Turn 3: closing review.
- **Ahmed** — Turn 2: `deep_cnn`, final test evaluation (`--run-test`), error analysis, Grad-CAM, robustness, slides 7–12.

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

# Full training pipeline (NO test evaluation)
.venv\Scripts\python run_all.py

# Individual Turn 1 & Turn 2 modules
.venv\Scripts\python -m src.eda
.venv\Scripts\python -m src.baselines [--smoke]
.venv\Scripts\python -m src.simple_cnn [--smoke]
.venv\Scripts\python -m src.transfer [--smoke]
.venv\Scripts\python -m src.ablations [--smoke]
.venv\Scripts\python -m src.deep_cnn [--smoke]
.venv\Scripts\python -m src.evaluate_final --dry-run-val
.venv\Scripts\python -m src.evaluate_final --run-test   # single frozen test run
.venv\Scripts\python -m src.error_analysis
.venv\Scripts\python -m src.gradcam
.venv\Scripts\python -m src.robustness

# Paper phase (external generalization & comparison)
.venv\Scripts\python -m src.external_data   # preprocess data/external/ (720 imgs)
.venv\Scripts\python -m src.external_eval   # evaluate 6 frozen models on external set
```

## Paper Phase Deliverables
- [docs/paper_notes.md](docs/paper_notes.md) — Summary of Paul, Mohan & Sehgal (IEEE RAICS 2020, `arXiv:2011.13741`).
- [results/paper/comparison.md](results/paper/comparison.md) — Comparison of our 6 frozen models against the paper's reported Model 1 & Model 2 numbers.
- [results.ipynb](results.ipynb) — Executed results notebook (loads saved models/results only; trains nothing).
- [slides/presentation.pptx](slides/presentation.pptx) — Final 13-slide presentation deck.

## Key Rules
- Deterministic `SEED=42`, 80/20 stratified train/val split (`21,964` / `5,491`).
- No horizontal flips; augmentation on training data only.
- Test set is untouched until Turn 2 final evaluation (`--run-test`) after models are frozen.
- See `AGENTS.md` for full team rules and code contracts.
