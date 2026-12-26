# Author: Adnan
"""End-to-end runner for Turn 1 pipeline (A-03 EDA through A-08 ablations).

Does NOT run the test set evaluation. Test evaluation is reserved for Turn 2
after both teammates agree models are frozen.

Author: Adnan
"""

from __future__ import annotations

import argparse

from src import ablations, baselines, eda, simple_cnn, transfer
from src.metrics import build_results_table


def main() -> None:
    """Run Turn 1 stages in order and rebuild results/summary.{csv,md}.

    Author: Adnan
    """
    parser = argparse.ArgumentParser(description="Run Sign Language MNIST Turn 1 pipeline.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run quick 1-epoch smoke tests writing only to scratch/.",
    )
    args = parser.parse_args()

    print("=== [1/6] A-03: EDA ===")
    if not args.smoke:
        eda.run_eda()
    else:
        print("Skipping full EDA figure generation in --smoke mode.")

    print("=== [2/6] A-05: Baselines (logreg, mlp) ===")
    baselines.train(smoke=args.smoke)

    print("=== [3/6] A-06: SimpleCNN (plain & aug) ===")
    simple_cnn.train(smoke=args.smoke)

    print("=== [4/6] A-07: Transfer learning (ResNet18) ===")
    transfer.train(smoke=args.smoke)

    print("=== [5/6] A-08: Ablations (15 epochs each) ===")
    ablations.train(smoke=args.smoke)

    print("=== [6/6] Build results table ===")
    if not args.smoke:
        df = build_results_table()
        print(df.to_string(index=False))
    else:
        print("Smoke mode complete (outputs written to scratch/ only).")


if __name__ == "__main__":
    main()
