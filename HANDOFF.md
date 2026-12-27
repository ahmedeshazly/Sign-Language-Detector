# HANDOFF.md

- **From:** Ahmed (Person B)
- **To:** Adnan (Person A)
- **Date:** 2026-12-26
- **Finished step IDs:** A-01..A-10, B-00..B-12, A-11, A-12, P-01..P-04, P-08..P-11 (P-05..P-07 skipped per updated scope)
- **Models frozen:** yes (all 6 models evaluated once on the held-out test set via `--run-test`; do NOT re-tune)

## How to run
```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python run_all.py --smoke          # quick check in scratch/
.venv\Scripts\python -m src.evaluate_final --dry-run-val
.venv\Scripts\python -m src.error_analysis
.venv\Scripts\python -m src.gradcam
.venv\Scripts\python -m src.robustness
```
Note: `results/*_test.json` already exist. `evaluate_final.py` refuses to re-run `--run-test` without `--force`.

## Final Validation & Test Table (`results/summary.md`)
| model | val accuracy | test accuracy | test macro_f1 | drop (pp) | test errors / 7,172 |
|---|---:|---:|---:|---:|---:|
| deep_cnn | 1.000000 | **1.000000** | 1.000000 | 0.00 | 0 |
| transfer | 1.000000 | **0.999303** | 0.999444 | 0.07 | 5 |
| simple_cnn_aug | 1.000000 | **0.997630** | 0.997639 | 0.24 | 17 |
| simple_cnn | 1.000000 | **0.982432** | 0.982960 | 1.76 | 126 |
| mlp | 0.994719 | **0.781372** | 0.761260 | 21.33 | 1,568 |
| logreg | 0.999272 | **0.697434** | 0.674162 | 30.18 | 2,170 |

## Robustness on Validation Only (`results/robustness.csv`)
| perturbation | setting | val_accuracy |
|---|---|---:|
| clean | none | 1.000000 |
| gaussian_noise | sigma=0.05 | 0.962666 |
| gaussian_noise | sigma=0.1 | 0.457294 |
| gaussian_noise | sigma=0.2 | 0.101621 |
| brightness | delta=-0.2 | 1.000000 |
| brightness | delta=+0.2 | 0.998543 |
| rotation | 5 deg | 1.000000 |
| rotation | 10 deg | 1.000000 |
| rotation | 20 deg | 0.989801 |

## Known issues & limitations
- **Zero test errors for `deep_cnn`:** Error analysis and Grad-CAM confirm `0/7,172` wrong test predictions (`M/N=0`, `R/U=0`, `G/H=0`), so the "Wrong" row of `figures/gradcam_deep_cnn.png` is intentionally blank. Context from smaller models (`simple_cnn`: `Y->V 39`, `G->H 31`; `simple_cnn_aug`: `G->T 13`, `E->S 4`; `transfer`: `E->M 3`, `Y->S 1`, `M->N 1`) is documented in `slides/ahmed.md`.
- **Gaussian noise fragility:** `deep_cnn` drops to `0.457` at `sigma=0.1` and `0.102` at `sigma=0.2` because training augmentation only used `RandomAffine`.
- **Near-duplicate val leakage:** As found in A-03, val accuracy is optimistic for `logreg` and `mlp`, which drop 30.18 pp and 21.33 pp on test.
- **sklearn version warning:** Local env had `scikit-learn 1.8.0` vs `1.10.0` in `requirements.txt` (`InconsistentVersionWarning`, predictions matched identically).
- **Environment note:** Trained `deep_cnn` on CUDA (`NVIDIA GeForce RTX 3070 Ti`, `torch==2.5.1+cu121`). Checkpoint `models/deep_cnn.pt` is `4.41 MB`.

## B-11 Summary of Adnan's Turn 1 Code
Adnan's pipeline is cleanly structured around `src/common.py`, which fixes `SEED=42`, loads the gzipped CSVs while remapping labels above 9 down by 1 (skipping `J`), creates the 80/20 stratified train/val split, and provides `DataLoader`s with training-only `RandomAffine` augmentation (no horizontal flips). `src/train_utils.py` implements a shared PyTorch `fit()` loop with cross-entropy loss, optional LR scheduling, early stopping, best-validation-loss checkpoint restoration, and curve plotting, while `src/metrics.py` handles evaluation JSON logging, confusion matrices, and the aggregated `summary.{csv,md}` tables. `src/eda.py` checks class balance, pixel statistics, and exact/near-duplicate leakage across splits (finding 0 exact duplicates but close L2 nearest neighbors between val and train). Finally, `baselines.py` (`logreg`, `mlp`), `simple_cnn.py` (plain and augmented 3-block CNNs), `transfer.py` (two-phase ResNet18 resizing to 64×64 and normalizing inside `forward`), and `ablations.py` all follow the shared `train(smoke)` / `load(name) -> predict(images_uint8)` contract so every model could be evaluated identically.

## A-11 Summary of Ahmed's Turn 2 Code
Ahmed's `src/deep_cnn.py` implements a compact 3-stage VGG-style CNN (64/128/256 channels, two `Conv 3x3 + BN + ReLU` layers per stage) using global average pooling and `Dropout(0.4)` instead of a large flatten head, keeping `models/deep_cnn.pt` at 4.41 MB while reaching 1.000000 on both validation and test. `src/evaluate_final.py` safely enforces the single-use test rule—requiring `--run-test`, checking all six checkpoints exist, refusing to overwrite existing `*_test.json` files without `--force`, and reproducing all validation metrics via `--dry-run-val`. `src/error_analysis.py` and `src/gradcam.py` inspect the frozen test predictions (0/7,172 errors for `deep_cnn`, Grad-CAM hooked on `stage3[1][0]` at 7×7 before the final `MaxPool`), and `src/robustness.py` measures validation-only stability under brightness, rotation, and Gaussian noise (revealing strong rotation invariance but severe collapse at `sigma >= 0.1`). All metrics in `HANDOFF.md` and `slides/ahmed.md` match the raw `results/*.json` files exactly.

## Next step
All turns and paper-phase steps complete (P-01..P-04, P-08..P-11; P-05..P-07 skipped). Ready for final presentation (`slides/presentation.pptx`, `results.ipynb`, `results/paper/comparison.md`).

## Paper Phase Summary (Ahmed)
- **External Generalization (`danrasband/asl-alphabet-test`, 720 images, 30/letter):**
  - `simple_cnn_aug`: **0.133333** (macro F1 `0.108905`)
  - `deep_cnn`: **0.116667** (macro F1 `0.094621`)
  - `simple_cnn`: **0.101389** (macro F1 `0.080409`)
  - `transfer`: **0.101389** (macro F1 `0.086334`)
  - `logreg`: **0.047222** (macro F1 `0.039572`)
  - `mlp`: **0.040278** (macro F1 `0.039918`)
- **Comparison (`results/paper/comparison.md`):** Paul et al. (2020) reported `70.97%` (Model 1) and `74.58%` (Model 2) on the same 720-image external set using `int8` TFLite models trained on >100k multi-domain images, whereas our `float32` models trained solely on Sign Language MNIST drop to 4%–13% under real-world cluttered backgrounds.
- **Key Takeaway:** 100% accuracy on Sign Language MNIST does not generalize to new people or backgrounds.
