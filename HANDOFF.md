# HANDOFF.md

- **From:** Ahmed (Person B)
- **To:** Adnan (Person A)
- **Date:** 2026-12-26
- **Finished step IDs:** B-00, B-01, B-02, B-03, B-04, B-05, B-06, B-07, B-08, B-09, B-10, B-12 (B-11 personal summary left for Ahmed)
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

## Next step
Adnan (Person A) begins Turn 3 (closing review, merge test numbers into slides 4–6 using `slides/ahmed.md`, final presentation polish). Ahmed still needs to write his own 3–4 sentence summary for B-11.
