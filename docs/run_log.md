# Paper Phase Run Log

Author: Ahmed

---

## P-01 — Setup fix
**Change:** Added `--extra-index-url https://download.pytorch.org/whl/cu121` as line 1 of `requirements.txt`.  
**Command:** `py -3.12 -m venv .venv; .venv\Scripts\python -m pip install --upgrade pip; .venv\Scripts\pip install -r requirements.txt`  
**Verification:**
```
.venv\Scripts\python -c "import numpy, pandas, sklearn, torch, torchvision, matplotlib, joblib; print(...)"
numpy: 2.5.5 pandas: 3.1.2 sklearn: 1.10.0 torch: 2.5.1+cu121 cuda: True NVIDIA GeForce RTX 3050 Laptop GPU
```
**Status:** PASS (fresh `.venv` installation succeeded; CUDA active).

---

## P-02 — Read the paper
**Source:** `https://arxiv.org/pdf/2011.13741` downloaded to `scratch/paper.pdf` (6 pages).  
**Check:** Extracted full text of all 6 pages and rendered Page 3 (Fig. 2a & Fig. 2b) at high resolution. Verified exact layer shapes and parameter count (`320 + 18,496 + 73,856 + 66,048 + 12,312 = 171,032`), matching Section IV.B.  
**Output:** `docs/paper_notes.md`, `docs/assumptions.md`.  
**Status:** PASS.

---

## P-05..P-07 — Skipped per updated scope
Removed `src/paper_cnn.py` and all `paper_cnn_*` checkpoints, results, and figures; keeping the six frozen Sign Language MNIST models only.

---

## P-03 — External data
**Dataset:** `danrasband/asl-alphabet-test` extracted to `data/external/` (gitignored).  
**File:** `src/external_data.py`  
**Command:** `.venv\Scripts\python -m src.external_data`  
**Output:**
```
Loaded 720 images, shape=(720, 28, 28), dtype=uint8, range=[5, 255]
Per-class counts (min=30, max=30): {'A': 30, ..., 'Y': 30}
Saved sample grid: figures/paper/external_sample_grid.png
```
**Status:** PASS (720 images, 30 per letter, sample grid visually verified).

---

## P-04 — Frozen models on external data
**File:** `src/external_eval.py`  
**Command:** `.venv\Scripts\python -m src.external_eval`  
**Output:**
```
[external_eval] Loaded external dataset: 720 images across 24 classes
[external_eval] logreg          acc=0.047222 macro_f1=0.039572 best_recall=T(0.20) worst_recall=A(0.00)
[external_eval] mlp             acc=0.040278 macro_f1=0.039918 best_recall=Q(0.17) worst_recall=C(0.00)
[external_eval] simple_cnn      acc=0.101389 macro_f1=0.080409 best_recall=P(0.80) worst_recall=A(0.00)
[external_eval] simple_cnn_aug  acc=0.133333 macro_f1=0.108905 best_recall=P(0.70) worst_recall=A(0.00)
[external_eval] transfer        acc=0.101389 macro_f1=0.086334 best_recall=H(0.43) worst_recall=A(0.00)
[external_eval] deep_cnn        acc=0.116667 macro_f1=0.094621 best_recall=P(0.73) worst_recall=A(0.00)
```
**Status:** PASS (all 6 JSON files and confusion matrices generated in `results/paper/` and `figures/paper/`).

---

## P-08 — Comparison table
**Output:** `results/paper/comparison.md`  
**Check:** Includes all 6 frozen models (`deep_cnn`, `transfer`, `simple_cnn_aug`, `simple_cnn`, `mlp`, `logreg`) alongside Paul et al. (2020) Model 1 and Model 2 reported numbers, with explicit notes on data differences, float32 vs int8 precision, and that we did not implement the paper's model.  
**Status:** PASS.

---

## P-09 — Results notebook
**Output:** `results.ipynb`  
**Command:** `.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace results.ipynb`  
**Result:** Executed all cells without error (Restart and Run All); wrote 669,694 bytes with tables, checkpoint verification, and inline figures. Trains nothing.  
**Status:** PASS.

---

## P-10 — Presentation
**Outputs:** `slides/presentation.pptx` (13 slides), `requirements.txt` (`python-pptx==1.0.2` added).  
**Check:** All numbers loaded directly from `results/*.json`, `results/robustness.csv`, and `results/paper/*_external.json`; includes speaker notes (`Author: Adnan` / `Author: Ahmed`), figures, paper overview, external comparison, methodological differences, and explicit statement that 100% on Sign MNIST does not show generalization to new people or backgrounds.  
**Status:** PASS.

---

## P-11 — Handoff & fresh clone verification
**Updated:** `README.md`, `HANDOFF.md`, `run_all.py`.  
**Command (in `scratch/fresh_clone`):** `python -m src.evaluate_final --dry-run-val`  
**Output:**
```
  [logreg        ] val accuracy=0.999272 macro_f1=0.999292
  [mlp           ] val accuracy=0.994719 macro_f1=0.994894
  [simple_cnn    ] val accuracy=1.000000 macro_f1=1.000000
  [simple_cnn_aug] val accuracy=1.000000 macro_f1=1.000000
  [transfer      ] val accuracy=1.000000 macro_f1=1.000000
  [deep_cnn      ] val accuracy=1.000000 macro_f1=1.000000
```
**Status:** PASS (verified from fresh clone without re-running any test evaluation).
