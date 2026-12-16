"""Explicit evaluator asset provisioning; never runs during API startup.

Run manually, or in the Render build with --if-enabled. Nothing downloads when
GENSTUDIO_ENABLE_EVALUATION is false. Contains no database or key access.
"""
from __future__ import annotations

import argparse
import os


def prepare() -> None:
    from api import evaluation
    from api.evaluate import download_weights
    from api.mnist_data import load_mnist

    download_weights(evaluation.weights_path())  # pinned official release SHA-256
    # The evaluator reads only the test split, but torchvision requires all four
    # official raw files to be present before it will open either split.
    _, test = load_mnist(download=True)
    if len(test) != evaluation.TEST_SET_SIZE:
        raise evaluation.EvaluationError("official MNIST test count differs from the protocol")
    print("Evaluator assets prepared: verified Inception weights and official MNIST cache.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--if-enabled", action="store_true")
    args = parser.parse_args(argv)
    enabled = os.environ.get("GENSTUDIO_ENABLE_EVALUATION", "").strip().lower() in ("1", "true")
    if args.if_enabled and not enabled:
        print("Evaluator disabled; no assets downloaded.")
        return
    prepare()


if __name__ == "__main__":
    main()
