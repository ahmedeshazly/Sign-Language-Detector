# Golden prompt: Ahmed (Person B)

Read and follow `AGENTS.md`. I am **Ahmed**; my teammate is **Adnan**. Label my work `Author: Ahmed` and commit as `[Ahmed] B-xx: ...`. Do the steps in order, using the step protocol. Start by running the session start checks, then propose the next unfinished step.

## Before turn 1
**B-00 Repo preparation.** I already created the repo. Help me add Adnan as a collaborator with write access, compress both CSVs with gzip into `data/`, and push them with `AGENTS.md` and both prompts.
Pass when: a fresh clone contains all of these. Then stop until Adnan's handoff.

## Turn 2

**B-01 Take over.** Set up `.venv` from `requirements.txt`, read `HANDOFF.md`, load every checkpoint and recompute validation accuracy.
Pass when: numbers match `results/`. Report any mismatch before going on.

**B-02 Review.** Check split, label remap, leakage findings, augmentation, metrics code and checkpoint selection. List problems by severity. Change nothing without agreement.

**B-03 Deep CNN.** `deep_cnn.py`: three stages of two Conv 3x3 + BatchNorm + ReLU layers (64, 128, 256 channels) with MaxPool, global average pooling, dropout 0.4, Linear 24. AdamW lr 1e-3, weight decay 1e-2, ReduceLROnPlateau (factor 0.5, patience 3), up to 40 epochs, early stopping patience 8, augmented loader.
Pass when: checkpoint, curves and validation JSON exist.

**B-04 Evaluation script.** `evaluate_final.py` loads all six models. It refuses to run without `--run-test`, if a checkpoint is missing, or if test results already exist (override `--force` only when both of us agree).
Pass when: a dry run on validation data writing to `scratch/` works.

**B-05 Final evaluation.** Ask me to confirm that Adnan and I agree everything is frozen. Then run once. Save each model's JSON, predictions in `results/predictions/`, confusion matrices for the best models and the summary table.
Pass when: all six models are in `summary.md`. No tuning afterwards.

**B-06 Error analysis.** `error_analysis.py`: the five most confused pairs of `deep_cnn` from the real matrix, with misclassified examples. Comment on M/N, R/U and G/H whether or not they appear.

**B-07 Grad-CAM.** `gradcam.py`: hook the last conv layer; 4 correct and 4 wrong samples in one figure.

**B-08 Validation vs test gap.** Compare the numbers and the per-class drop. Present different signers and near-copy leakage as hypotheses, and say what the evidence does and does not show.

**B-09 Robustness (optional).** On validation only: Gaussian noise sigma 0.05/0.1/0.2, brightness -0.2/+0.2, rotation 5/10/20°. One table and one figure.

**B-10 Slides** as `slides/ahmed.md`: write 7, 9 and 10, draft 8, 11 and 12, and list test numbers to add to slides 4-6. Each has a title, 3-4 bullets, a figure path and speaker notes.

**B-11 Adnan's code.** Walk me through it, quiz me, then let **me** write the 3-4 sentence summary.

**B-12 Handoff.** Add my steps to `run_all.py` (test evaluation only with `--run-test`), update `README.md` and `HANDOFF.md`, verify from a fresh clone with `--smoke`, push.
