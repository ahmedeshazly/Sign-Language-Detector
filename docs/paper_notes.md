# Paper Notes: Paul, Mohan, Sehgal (2020)

Author: Ahmed  
Source: *Rethinking Generalization in American Sign Language Prediction for Edge Devices with Extremely Low Memory Footprint*, Aditya Jyoti Paul, Puranjay Mohan, Stuti Sehgal (IEEE RAICS 2020, [arXiv:2011.13741](https://arxiv.org/pdf/2011.13741)).  
Checked against: `scratch/paper.pdf` (6 pages, text + high-resolution render of Page 3 Fig. 2).

---

## 1. Datasets Used in the Paper
The paper combines **four** datasets (24 static ASL classes: `A`–`Y` excluding motion letters `J` and `Z`):
1. **Sign Language MNIST (Kaggle, Tecperson [20]):** 27,455 train / 7,172 test `28x28` grayscale images (expanded from 1,704 uncropped color images via ImageMagick).
2. **Kaggle ASL Alphabet (Akash [21]):** Originally 87,000 `200x200` images (29 classes × 3,000) + 29 test images. Dropping `J`, `Z`, `Space`, `Nothing`, `Delete` leaves **72,000 train / 24 test** images.
3. **Self-collected OpenMV H7 Camera Dataset:** `240x240` images (~400 per 24 classes), downscaled to `28x28` with `cv2.INTER_AREA`, shuffled and split **10% train / 90% test** (~960 train, ~8,640+ test; paper reports merged test set is ~23,600 images with the majority from this dataset).
   - **Merged Train Set:** Datasets 1 + 2 + 3 train splits merged → **> 100,000** (`> 10^5`) images.
   - **Merged Test Set:** Datasets 1 + 2 + 3 test splits merged → **~23,600** images.
4. **ASL Alphabet Test (Kaggle, Dan Rasband [22]):** External generalization test set with noisy real-world backgrounds. 870 images (30 × 29 classes) → **720 images** (24 classes × 30) after dropping `J`, `Z`, `Space`, `Nothing`, `Delete`.

---

## 2. Architecture (Fig. 2a & Fig. 2b, Page 3)
Designed in TensorFlow 2.3 for deployment on an OpenMV H7 (ARM Cortex-M7, 496 KB framebuffer RAM; largest TFLite model loaded was 220 KB, proposed int8 model is **185 KB**).

Exact layer-by-layer specification read from Fig. 2a (float32 Netron graph) and Fig. 2b (quantized int8 graph with exact intermediate shapes):

| # | Layer | Output Shape | Parameters |
|---|---|---|---|
| 0 | Input | `(B, 1, 28, 28)` | 0 |
| 1 | `Conv2d(1, 32, kernel_size=3, padding=0)` + ReLU | `(B, 32, 26, 26)` | `3×3×1×32 + 32 = 320` |
| 2 | `MaxPool2d(2, 2)` | `(B, 32, 13, 13)` | 0 |
| 3 | `Dropout(0.25)` | `(B, 32, 13, 13)` | 0 |
| 4 | `Conv2d(32, 64, kernel_size=3, padding=0)` + ReLU | `(B, 64, 11, 11)` | `3×3×32×64 + 64 = 18,496` |
| 5 | `MaxPool2d(2, 2)` | `(B, 64, 5, 5)` | 0 |
| 6 | `Dropout(0.25)` | `(B, 64, 5, 5)` | 0 |
| 7 | `Conv2d(64, 128, kernel_size=3, padding=0)` + ReLU | `(B, 128, 3, 3)` | `3×3×64×128 + 128 = 73,856` |
| 8 | `MaxPool2d(2, 2)` | `(B, 128, 1, 1)` | 0 |
| 9 | `Dropout(0.25)` | `(B, 128, 1, 1)` | 0 |
| 10 | `Flatten` | `(B, 128)` | 0 |
| 11 | `Linear(128, 512)` + ReLU | `(B, 512)` | `128×512 + 512 = 66,048` |
| 12 | `Dropout(0.25)` | `(B, 512)` | 0 |
| 13 | `Linear(512, 24)` (+ Softmax in Keras; logits in PyTorch) | `(B, 24)` | `512×24 + 24 = 12,312` |
| **Total** | | | **171,032** |

The parameter count matches **171,032** exactly as stated in Section IV.B of the paper. (No BatchNorm layers are present in Fig. 2.)

---

## 3. Augmentation Strategies
- **Model 1 (Standard Augmentation):** `±20°` rotation, random `20x20` crop resized back to `28x28`, minor contrast changes.
- **Model 2 (Interpolation Augmentation):** Resized original `240x240` images down to `28x28` using 5 OpenCV interpolation methods: `INTER_NEAREST`, `INTER_LINEAR`, `INTER_AREA`, `INTER_CUBIC`, `INTER_LANCZOS4`. Total augmented dataset size was kept equal to Model 1.

---

## 4. Training & Quantization Settings
- **Framework & Hardware:** TensorFlow 2.3 on Kaggle TPU (8 cores).
- **Loss:** Categorical cross-entropy.
- **Optimizer:** Adam (`lr=0.001`, `beta1=0.9`, `beta2=0.999`, `epsilon=1e-7`).
- **Callbacks:** `ReduceLROnPlateau` monitoring **validation accuracy** (`factor=0.2`, `patience=5`); `ModelCheckpoint` saving best weights.
- **Epochs:** 40 epochs.
- **Batch size & seed:** Not stated in the paper (we assume `batch_size=128`, `SEED=42`).
- **Post-training Quantization:** TFLite Full Integer Quantization (`int8`, range `[-128, 127]`) using a representative subset of the test set; inputs/outputs kept in `float32` for best accuracy.

---

## 5. Reported Results (Table 1, Page 5)
| Model | Augmentation | Train Acc (%) | Test Acc Float32 (%) | Test Acc Int8 (%) | Generalization Acc (Int8, External 720, %) |
|---|---|---:|---:|---:|---:|
| Model 1 | Rotation ±20°, 20×20→28×28 crop, contrast | 92.96 | 98.53 | 95.28 | 70.97 |
| Model 2 | 5-way OpenCV interpolation (240×240→28×28) | 92.63 | 99.02 | 98.84 | 74.58 |

---

## 6. What Cannot Be Reproduced Exactly
1. **Merged 3-dataset training & ~23,600-image test set:** The self-collected OpenMV H7 dataset (~9,600 images) is not publicly linked, and we train strictly on our fixed Sign Language MNIST 80/20 split (`21,964` train / `5,491` val) and test on Sign Language MNIST test (`7,172`) + Dan Rasband's external test (`720`).
2. **Model 2's interpolation augmentation:** Requires high-resolution `240x240` source images; Sign Language MNIST is already `28x28`, so we cannot generate `240x240 -> 28x28` multi-interpolation variants from it.
3. **TFLite int8 quantization:** We evaluate our PyTorch models in `float32`, whereas the paper's external generalization numbers (70.97%, 74.58%) are from TFLite `int8` models.
4. **Unstated hyperparameters:** Batch size, exact contrast jitter bounds, exact validation split of the merged dataset, and random seed are not reported in the paper.
