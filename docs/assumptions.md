# Assumptions Log

Author: Ahmed

This file records every assumption made where the paper (Paul, Mohan, Sehgal, IEEE RAICS 2020, arXiv:2011.13741) is silent or where our Sign Language MNIST setup differs.

1. **Python version for `.venv` (P-01):** Used Python 3.12 (`py -3.12 -m venv .venv`) because `torch==2.5.1+cu121` wheels are published up to Python 3.12 (not 3.14).
2. **Paper CNN input/output contract (P-05):** The paper's Keras/Netron diagram (Fig. 2a) ends with `Dense(24, activation='softmax')`. Following our repo's `AGENTS.md` code contract ("Torch models take `(B,1,28,28)` in `[0,1]` and return 24 logits"), `PaperCNN.forward()` returns raw logits `(B, 24)` and uses `nn.CrossEntropyLoss()`, which is mathematically equivalent to categorical cross-entropy with softmax.
3. **Paper CNN pooling and padding (P-05):** Fig. 2b shows spatial dimensions `28x28 -> 26x26 -> 13x13 -> 11x11 -> 5x5 -> 3x3 -> 1x1`, confirming `padding=0` (`valid` padding) on all three `3x3` Conv2d layers and `MaxPool2d(kernel_size=2, stride=2)` (floor division).
4. **Paper CNN batch size (P-06):** The paper does not state its mini-batch size; we use `batch_size=128` to match our repo's `get_loaders()` default.
5. **Paper augmentation contrast range (P-06):** The paper describes Model 1's augmentation as "+/- 20° rotation, random cropping with 20x20 crops followed by resizing to 28x28, minor changes in contrast" without specifying the contrast factor range. As instructed, we use `ColorJitter(contrast=(0.9, 1.1))` (with `degrees=20` rotation and `RandomCrop(20)` resized back to `28x28` with bilinear interpolation).
6. **External dataset preprocessing (P-03):** The paper states Dan Rasband's ASL Alphabet Test dataset has 870 images (30 per 29 classes), and 24 classes (720 images) are kept after dropping J, Z, Space, Nothing, Delete. We convert each image to grayscale, center-crop to a square (`min(H, W)`), and resize to `28x28` using `INTER_AREA` (Pillow `Image.BOX` / OpenCV `INTER_AREA` equivalent; we use OpenCV `cv2.INTER_AREA` or Pillow/exact area resampling—verified in `src/external_data.py`), returning `uint8` `(720, 28, 28)`.
7. **Evaluation precision (P-07/P-08):** Our models are evaluated in `float32` in PyTorch, whereas the paper's Table 1 "Generalization Acc." (70.97% for Model 1, 74.58% for Model 2) is reported for post-training `int8` TFLite models (though the paper also notes float32 vs int8 on their merged test set).
