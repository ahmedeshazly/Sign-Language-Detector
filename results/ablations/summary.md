# Ablation Summary (Validation Only, 15 Epochs)

| experiment | change | augment | dropout | lr | epochs | best_epoch | val_accuracy | val_macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | none (simple_cnn_aug base) | True | 0.5 | 0.001 | 15 | 14 | 1.0 | 1.0 |
| no_aug | augment=False | False | 0.5 | 0.001 | 15 | 14 | 1.0 | 1.0 |
| dropout_0 | dropout=0.0 | True | 0.0 | 0.001 | 15 | 14 | 0.999636 | 0.999603 |
| dropout_025 | dropout=0.25 | True | 0.25 | 0.001 | 15 | 14 | 0.999818 | 0.999822 |
| lr_1e2 | lr=1e-2 | True | 0.5 | 0.01 | 15 | 14 | 0.999454 | 0.999456 |
| lr_1e4 | lr=1e-4 | True | 0.5 | 0.0001 | 15 | 15 | 0.996176 | 0.996096 |
