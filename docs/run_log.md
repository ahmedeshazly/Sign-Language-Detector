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
