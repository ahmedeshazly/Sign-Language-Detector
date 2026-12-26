# Ahmed's Slides (Turn 2: Slides 7–12 + Test Updates for Slides 4–6)

## Test Numbers to Add to Slides 4–6 (Adnan's slides)
- **Slide 4 (`logreg` & `mlp` baselines):**
  - `logreg`: val `0.999272` → test **`0.697434`** (macro F1 `0.674162`, **−30.18 pp**, 2,170 errors)
  - `mlp`: val `0.994719` → test **`0.781372`** (macro F1 `0.761260`, **−21.33 pp**, 1,568 errors)
- **Slide 5 (`simple_cnn` & `simple_cnn_aug`):**
  - `simple_cnn`: val `1.000000` → test **`0.982432`** (macro F1 `0.982960`, **−1.76 pp**, 126 errors)
  - `simple_cnn_aug`: val `1.000000` → test **`0.997630`** (macro F1 `0.997639`, **−0.24 pp**, 17 errors)
- **Slide 6 (`transfer` ResNet18):**
  - `transfer`: val `1.000000` → test **`0.999303`** (macro F1 `0.999444`, **−0.07 pp**, 5 errors; 42.76 MB)

---

## Slide 7 — Deep CNN Architecture & Training
- **Title:** Deep CNN: Stronger Inductive Bias in 4.41 MB
- **Bullets:**
  - Three stages of two `Conv 3x3 + BatchNorm + ReLU` layers (`64 -> 128 -> 256` channels) with `MaxPool`.
  - Global average pooling + `Dropout(0.4)` + `Linear(24)` replaces large flatten heads.
  - Trained with `AdamW(lr=1e-3, weight_decay=1e-2)`, `ReduceLROnPlateau(factor=0.5, patience=3)`, up to 40 epochs (patience 8), augmented loader.
  - Reaches **1.000000** validation accuracy (`4.41 MB` checkpoint vs `42.76 MB` for ResNet18).
- **Figure:** `figures/deep_cnn_curves.png`
- **Speaker notes:** Author: Ahmed. Explain why double-conv VGG-style stages + GAP keep parameter count small (4.41 MB) while expanding receptive field and spatial invariance.

## Slide 8 (Draft) — Final Held-Out Test Comparison
- **Title:** Final Test Results: Convolutional Models Dominate
- **Bullets:**
  - Single frozen evaluation on all 7,172 test images (`evaluate_final.py --run-test`).
  - `deep_cnn`: **1.000000** (0 errors), `transfer`: **0.999303** (5 errors), `simple_cnn_aug`: **0.997630** (17 errors).
  - `simple_cnn`: **0.982432** (126 errors) vs `mlp`: **0.781372** (1,568 errors) vs `logreg`: **0.697434** (2,170 errors).
  - Training-only `RandomAffine` augmentation cut `simple_cnn` errors from 126 down to 17 (−86.5%).
- **Figure:** `figures/deep_cnn_test_cm.png`
- **Speaker notes:** Author: Ahmed. Emphasize that all 6 models were frozen before touching the test set once.

## Slide 9 — Error Analysis & Focus Pairs
- **Title:** Where Do Errors Actually Happen?
- **Bullets:**
  - `deep_cnn` achieved **0/7,172 errors** on the test set (`M/N = 0`, `R/U = 0`, `G/H = 0`).
  - Smaller models show classic handshape confusions: `simple_cnn` top pairs are `Y->V (39)`, `G->H (31)`, `N->U (20)`, `R->V (12)`.
  - `simple_cnn_aug` reduced errors to `G->T (13)` and `E->S (4)`.
  - `transfer` (ResNet18) made only 5 errors: `E->M (3)`, `Y->S (1)`, `M->N (1)`.
- **Figure:** `figures/error_analysis_examples.png`
- **Speaker notes:** Author: Ahmed. Note that M/N appears once in ResNet18 (`M->N: 1`) and G/H appears prominently in unaugmented `simple_cnn` (`G->H: 31`), confirming those handshape ambiguities are real even though `deep_cnn` resolves them on this test split.

## Slide 10 — Grad-CAM Interpretability
- **Title:** What Deep CNN Looks At (Grad-CAM)
- **Bullets:**
  - Hooked the last convolutional layer (`stage3[1][0]`, 7×7 spatial maps before final `MaxPool`).
  - Correctly classified test samples focus attention directly on the hand/finger silhouette rather than background borders.
  - Only 4 correct samples are populated because `deep_cnn` made **0 wrong predictions** on the test set.
- **Figure:** `figures/gradcam_deep_cnn.png`
- **Speaker notes:** Author: Ahmed. Walk through how Grad-CAM weights each channel by its global-average gradient with respect to the predicted logit.

## Slide 11 (Draft) — Validation vs Test Gap
- **Title:** Why Do Linear & MLP Models Collapse on Test?
- **Bullets:**
  - Huge drop on non-convolutional models: `logreg` **−30.18 pp** (worst class `T`: 1.000 → 0.363), `mlp` **−21.33 pp** (worst class `R`: 0.954 → 0.389).
  - Convolutional models generalize far better (`simple_cnn` −1.76 pp, `simple_cnn_aug` −0.24 pp, `transfer` −0.07 pp, `deep_cnn` 0.00 pp).
  - **Hypothesis 1 (Near-copy leakage):** EDA found 10/10 sampled val images matched their nearest train neighbor's class (`L2` down to `0.0873`), inflating pixel-memorizing validation scores.
  - **Hypothesis 2 (Signer / shift mismatch):** Different signers, framing, or slight shifts in test break raw-pixel templates used by `logreg`/`mlp`, whereas convolutions + affine augmentation remain invariant.
- **Figure:** `figures/eda_nearest_neighbors.png`
- **Speaker notes:** Author: Ahmed. Explicitly state what the evidence shows (huge val–test gap for pixel-level models + near-copy neighbors in val) and does not prove (we do not have signer IDs to separate signer shift from framing shift).

## Slide 12 (Draft) — Robustness & Next Steps
- **Title:** Robustness to Perturbations & Limitations
- **Bullets:**
  - Validation-only stress tests on `deep_cnn`: clean `1.000`, brightness `±0.2` (`1.000` / `0.999`), rotation `5°/10°/20°` (`1.000` / `1.000` / `0.990`).
  - Severe fragility to additive Gaussian noise: `σ=0.05` (`0.963`), `σ=0.1` (`0.457`), `σ=0.2` (`0.102`).
  - Next steps: add noise/blur augmentation, collect multi-signer webcam images, and include temporal modeling for `J` and `Z`.
- **Figure:** `figures/robustness.png`
- **Speaker notes:** Author: Ahmed. Highlight that affine augmentation explains the strong rotation invariance while the lack of noise augmentation explains the collapse at `σ >= 0.1`.
