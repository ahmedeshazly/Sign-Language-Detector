# HANDOFF.md

- **From:** Adnan (Person A)
- **To:** Ahmed (Person B)
- **Date:** 2026-12-26
- **Finished step IDs:** A-01, A-02, A-03, A-04, A-05, A-06, A-07, A-08, A-09, A-10
- **Models frozen:** yes (Adnan's Turn 1 models are frozen; Ahmed should confirm after `deep_cnn` before running `--run-test`)

## How to run
```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python run_all.py --smoke   # quick check in scratch/
.venv\Scripts\python run_all.py           # full Turn 1 pipeline (no test set)
```
Individual loaders follow `AGENTS.md` contract: `load(name) -> predict(images_uint8) -> labels 0-23`.
- Checkpoints: `models/logreg.joblib`, `models/mlp.pt`, `models/simple_cnn.pt`, `models/simple_cnn_aug.pt`, `models/transfer.pt` (42.76 MB).

## Validation table (`results/summary.md`)
| model | split | accuracy | macro_f1 | notes |
|---|---|---:|---:|---|
| simple_cnn | val | 1.000000 | 1.000000 | 30 epochs, no aug |
| simple_cnn_aug | val | 1.000000 | 1.000000 | best ep 18, early stopped ep 23 |
| transfer | val | 1.000000 | 1.000000 | ResNet18 two-phase, best ep 4, 42.76 MB |
| logreg | val | 0.999272 | 0.999292 | `max_iter=200`, `ConvergenceWarning` |
| mlp | val | 0.994719 | 0.994894 | 784-512-256-24, best ep 23 |

See `results/ablations/summary.md` for the 6 single-factor 15-epoch ablations.

## Known issues & limitations
- **Near-duplicate risk (EDA A-03):** 0 exact byte-identical duplicates within or across splits (`exact_leakage_detected: False`), **but** 10/10 sampled validation images matched their nearest training neighbor's class, with normalized L2 distances as low as `0.0873` (`H`) and `0.1161` (`E`). Validation scores are therefore optimistic; the true test set (`--run-test` in Turn 2) will give the real generalization picture.
- **LogReg convergence warning:** `lbfgs` hit `max_iter=200` without full convergence (kept at `200` per spec and logged inside `results/logreg_val.json`).
- **Environment note:** Trained on CUDA (`NVIDIA GeForce RTX 3050`, `torch==2.5.1+cu121`).

## Next step
Ahmed (Person B) begins Turn 2 (`B-01` onward: `deep_cnn`, then after both agree models are frozen, `--run-test` final evaluation, error analysis, Grad-CAM, robustness, slides 7–12).
