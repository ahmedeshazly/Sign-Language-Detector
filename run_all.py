# Author: Adnan
# Edited by Ahmed: add Turn 2 stages (deep_cnn, optional --run-test evaluation, analysis, robustness).
"""End-to-end runner for Turn 1 + Turn 2 pipeline.

Test set evaluation only runs when --run-test is explicitly passed.

Author: Adnan
"""

from __future__ import annotations

import argparse

from src import (
    ablations,
    baselines,
    deep_cnn,
    eda,
    error_analysis,
    evaluate_final,
    external_data,
    external_eval,
    gradcam,
    robustness,
    simple_cnn,
    transfer,
)
from src.metrics import build_results_table


def main() -> None:
    """Run pipeline stages in order and rebuild results/summary.{csv,md}.

    Author: Adnan
    """
    parser = argparse.ArgumentParser(description="Run Sign Language MNIST pipeline.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run quick 1-epoch smoke tests writing only to scratch/.",
    )
    parser.add_argument(
        "--run-test",
        action="store_true",
        help="Run frozen final test evaluation and post-test analysis (Turn 2).",
    )
    args = parser.parse_args()

    print("=== [1/9] A-03: EDA ===")
    if not args.smoke:
        eda.run_eda()
    else:
        print("Skipping full EDA figure generation in --smoke mode.")

    print("=== [2/9] A-05: Baselines (logreg, mlp) ===")
    baselines.train(smoke=args.smoke)

    print("=== [3/9] A-06: SimpleCNN (plain & aug) ===")
    simple_cnn.train(smoke=args.smoke)

    print("=== [4/9] A-07: Transfer learning (ResNet18) ===")
    transfer.train(smoke=args.smoke)

    print("=== [5/9] A-08: Ablations (15 epochs each) ===")
    ablations.train(smoke=args.smoke)

    print("=== [6/9] B-03: DeepCNN ===")
    deep_cnn.train(smoke=args.smoke)

    print("=== [7/9] B-05: Final test evaluation (guarded by --run-test) ===")
    if args.run_test and not args.smoke:
        evaluate_final.run_evaluation(run_test=True)
        print("=== [8/9] B-06/B-07: Error analysis & Grad-CAM ===")
        error_analysis.run_error_analysis()
        gradcam.run_gradcam()
    else:
        print("Skipping test evaluation (pass --run-test without --smoke to run once).")

    print("=== [9/9] B-09: Robustness, external eval & summary table ===")
    if not args.smoke:
        robustness.run_robustness()
        if external_data.EXTERNAL_DIR.exists():
            external_eval.run_external_eval()
        else:
            print("Skipping external_eval (data/external/ not found).")
        df = build_results_table()
        print(df.to_string(index=False))
    else:
        print("Smoke mode complete (outputs written to scratch/ only).")


if __name__ == "__main__":
    main()
