# Model Comparison: Our Six Frozen Models vs. Paul et al. (2020)

Author: Ahmed

| Model | Training Data | Augmentation | Precision | Test Accuracy | External Accuracy (720 imgs) |
|---|---|---|---|---:|---:|
| `deep_cnn` (Ours) | Sign MNIST train split (21,964) | `RandomAffine` (±10°, ±10% shift, 0.9–1.1× scale) | float32 | 100.00% (1.000000) | 11.67% (0.116667) |
| `transfer` (ResNet18, Ours) | Sign MNIST train split (21,964) | `RandomAffine` (±10°, ±10% shift, 0.9–1.1× scale) | float32 | 99.93% (0.999303) | 10.14% (0.101389) |
| `simple_cnn_aug` (Ours) | Sign MNIST train split (21,964) | `RandomAffine` (±10°, ±10% shift, 0.9–1.1× scale) | float32 | 99.76% (0.997630) | 13.33% (0.133333) |
| `simple_cnn` (Ours) | Sign MNIST train split (21,964) | None | float32 | 98.24% (0.982432) | 10.14% (0.101389) |
| `mlp` (Ours) | Sign MNIST train split (21,964) | None | float32 | 78.14% (0.781372) | 4.03% (0.040278) |
| `logreg` (Ours) | Sign MNIST train split (21,964) | None | float32 | 69.74% (0.697434) | 4.72% (0.047222) |
| Paper Model 1 (Paul et al. 2020) | Merged 3 datasets (>100,000) | ±20° rot, 20×20→28×28 crop, contrast | float32 / int8 | 98.53% (float32) / 95.28% (int8) | 70.97% (int8) |
| Paper Model 2 (Paul et al. 2020) | Merged 3 datasets (>100,000) | 5-way OpenCV interpolation (240×240→28×28) | float32 / int8 | 99.02% (float32) / 98.84% (int8) | 74.58% (int8) |

## Key Methodological Differences
1. **We did not implement the paper's model:** The Paper Model 1 and Model 2 rows report the numbers published in Table 1 of Paul, Mohan, and Sehgal (IEEE RAICS 2020, `arXiv:2011.13741`).
2. **Different training and test data:** Our six models were trained solely on the Sign Language MNIST 80/20 training split (21,964 clean, cropped studio images) and tested on Sign Language MNIST test (7,172 images). The paper trained on a merged dataset of over 100,000 images (Sign Language MNIST + Kaggle ASL Alphabet + self-collected OpenMV H7 camera images) and evaluated test accuracy on a merged ~23,600-image test set.
3. **Precision difference on external test:** Our external accuracies on the 720-image `danrasband/asl-alphabet-test` set are from `float32` PyTorch models, whereas the paper's external generalization accuracies (70.97% and 74.58%) are from post-training `int8` TFLite models.
4. **Domain shift finding:** Reaching 100% on Sign Language MNIST test does not generalize to new people, lighting, or cluttered real-world backgrounds (`deep_cnn` drops from 100.00% to 11.67%; `simple_cnn_aug` reaches 13.33%), confirming why multi-domain training data (as in the paper) is essential for real-world deployment.
