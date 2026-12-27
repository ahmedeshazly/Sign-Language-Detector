# Assumptions Log

Author: Ahmed

This file records every assumption made where the paper (Paul, Mohan, Sehgal, IEEE RAICS 2020, arXiv:2011.13741) is silent or where our Sign Language MNIST setup differs.

1. **Python version for `.venv` (P-01):** Used Python 3.12 (`py -3.12 -m venv .venv`) because `torch==2.5.1+cu121` wheels are published up to Python 3.12 (not 3.14).
2. **External dataset preprocessing (P-03):** The paper states Dan Rasband's ASL Alphabet Test dataset has 870 images (30 per 29 classes), and 24 classes (720 images) are kept after dropping J, Z, Space, Nothing, Delete. We convert each image to grayscale, center-crop to a square (`min(H, W)`), and resize to `28x28` using area interpolation, returning `uint8` `(720, 28, 28)`.
3. **Evaluation precision (P-08):** Our models are evaluated in `float32` in PyTorch, whereas the paper's Table 1 "Generalization Acc." (70.97% for Model 1, 74.58% for Model 2) is reported for post-training `int8` TFLite models (though the paper also notes float32 vs int8 on their merged test set).
