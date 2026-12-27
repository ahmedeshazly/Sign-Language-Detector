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

## P-05 — Paper CNN architecture
**File:** `src/paper_cnn.py`  
**Command:** `.venv\Scripts\python -m src.paper_cnn --check-params`  
**Output:** `Total trainable parameters: 171,032` (exact match to Paul et al. 2020 Fig. 2 & Sec. IV.B).  
**Status:** PASS.
