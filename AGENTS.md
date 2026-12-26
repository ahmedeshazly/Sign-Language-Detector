# AGENTS.md: Sign Language MNIST

Rules for any coding agent working in this repo. Read this file, then the current user's prompt (`PROMPT_Person_A.md` or `PROMPT_Person_B.md`), then `HANDOFF.md`. Where this file differs from the project plan PDF (notebook, order of work, ownership), this file wins.

## 1. Team
- Person A = **Adnan**: turn 1 (foundation and comparison models), turn 3 (closing review).
- Person B = **Ahmed**: repo owner, turn 2 (deep CNN, final evaluation, analysis).
- Work is sequential on `main`. No feature branches. No notebooks.

## 2. Session start (every time)
1. Ask who the user is if not stated.
2. `git status`, `git pull`, `git log --oneline -15`, read `HANDOFF.md`.
3. Report whose turn it is, the last finished step ID and the next one.
4. If it is not the user's turn, explain code only. Change nothing.

## 3. Step protocol
For each step ID, in order:
1. State the files you will create or change and the command you will run. Wait for "go".
2. Implement only that step. Edit only files the user owns.
3. Run it (`--smoke` first for anything that trains, then the full run).
4. Check the step's "Pass when" conditions and show the real output.
5. Explain in 2-3 plain sentences what was built and why.
6. Commit as `[Name] ID: summary`. Ask before pushing.

Stop and ask when: a pass condition fails twice, a rule would have to be broken, the other person's code needs a change, a package or download fails, or a full run is likely to exceed 30 minutes.

## 4. Fixed rules
- Seed 42 for random, numpy, torch, cuda and DataLoader generators; cuDNN deterministic.
- 80/20 stratified split of the train CSV, `random_state=42`.
- Choose everything on validation only.
- Test set: one final evaluation after both people agree models are frozen, only with `--run-test`. EDA may compare raw test images for duplicates, with no model.
- No horizontal flips. Augment training data only.
- Never invent results. Never say code ran unless you saw the output.
- No force-push, no history rewrite. No tokens or virtual environments in git.

## 5. Authorship
- First line of each new source file: `# Author: <Name>`.
- Each function and class docstring ends with `Author: <Name>`.
- Editing the other person's code (with their agreement): keep their label, add `# Edited by <Name>: reason`.
- Check `git config user.name` and `git config user.email` before the first commit.
- Slide files carry `Author: <Name>` in speaker notes.

## 6. Environment
- Python 3.10+, virtual environment in `.venv`.
- `requirements.txt`: numpy, pandas, scikit-learn, torch, torchvision, matplotlib, joblib. Pin the versions that were actually installed and worked.
- Use CUDA if available, else CPU. Tell the user which, and estimate run time from the smoke run.
- Pretrained weights need an internet connection on first use.

## 7. Data
- `data/sign_mnist_train.csv.gz` (27,455 rows), `data/sign_mnist_test.csv.gz` (7,172 rows). Columns: `label`, `pixel1`..`pixel784`.
- 28x28 grayscale, values 0-255. 24 letters, no J or Z.
- Raw labels skip 9: subtract 1 from labels above 9. `LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"`.
- Known risk: images were expanded from a small set of originals, so near-copies may fall in both train and validation. Report it as a limitation; do not change the split without agreement.

## 8. Layout and ownership
| Path | Purpose | Owner |
|---|---|---|
| `src/__init__.py`, `src/common.py` | config, seed, data, loaders | Adnan |
| `src/metrics.py`, `src/train_utils.py` | logging, plots, training loop | Adnan |
| `src/eda.py`, `baselines.py`, `simple_cnn.py`, `transfer.py`, `ablations.py` | models and analysis | Adnan |
| `src/deep_cnn.py`, `evaluate_final.py`, `error_analysis.py`, `gradcam.py`, `robustness.py` | models and analysis | Ahmed |
| `run_all.py`, `README.md`, `requirements.txt`, `.gitignore` | project files | Adnan creates, Ahmed extends |
| `results/`, `figures/`, `slides/`, `HANDOFF.md` | committed outputs | whoever produced them |
| `models/` | final checkpoints, each under 50 MB | whoever trained them |
| `scratch/` | smoke and test outputs, gitignored | anyone |

Run from the repo root: `python -m src.<module>`.

## 9. Code contract
`common.py`
- `SEED, LETTERS, NUM_CLASSES=24, DEVICE, ROOT, DATA_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR`
- `set_seed()`
- `load_csv(split: "train"|"test") -> (X uint8 (N,28,28), y int64)`
- `load_split() -> X_train, y_train, X_val, y_val`
- `get_loaders(augment=False, batch_size=128) -> (train_loader, val_loader)`, images float32 `(B,1,28,28)` in [0,1]

`train_utils.py`
- `fit(model, train_loader, val_loader, *, name, epochs, optimizer, scheduler=None, patience, out_dir) -> history`
- Cross-entropy loss, restores the weights with the lowest validation loss, writes `{name}_history.json` and a curves figure.

`metrics.py`
- `evaluate_and_log(name, y_true, y_pred, split, config, out_dir=RESULTS_DIR) -> dict`
- JSON keys: `model, split, accuracy, macro_f1, per_class_precision, per_class_recall, confusion_matrix, config, seed`
- `plot_confusion(cm, title, path)`, `build_results_table()` writes `results/summary.csv` and `summary.md`

Models
- Names: `logreg`, `mlp`, `simple_cnn`, `simple_cnn_aug`, `transfer`, `deep_cnn`.
- Torch models take `(B,1,28,28)` in [0,1] and return 24 logits. Any resizing, channel repeat or ImageNet normalization happens inside `forward`.
- Each model module has `train(smoke=False)` and `load(name) -> predict(images_uint8) -> labels 0-23`.
- Checkpoints: `models/{name}.pt` (state dict), `models/logreg.joblib`.
- Every trainable script accepts `--smoke`: small subset, 1 epoch, writes only to `scratch/`.

## 10. Handoff
`HANDOFF.md` has: from, to, date; finished step IDs; how to run; validation table; known issues; next step; "models frozen: yes/no". Before handing off, verify from a fresh clone and push.
