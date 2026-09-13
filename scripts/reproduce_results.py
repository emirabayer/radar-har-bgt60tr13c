#!/usr/bin/env python3
"""One-command reproduction of the paper's main results.

Runs the canonical Random Forest LOSO pipeline and regenerates:
  * results/canonical_rf_predictions_fiveclass.csv  (+ six-class if --both)
  * results/confusion_matrix_fiveclass.png
  * the printed main results table (per-class P/R/F1, overall/macro/per-fold)

This is a thin wrapper over scripts/canonical_rf_loso.py so a stranger has a
single obvious entry point.

Example:
    python scripts/reproduce_results.py                 # five-class headline
    python scripts/reproduce_results.py --both          # five- and six-class
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_canonical(class_choice: str, data_dir: Path, jobs: int) -> None:
    sys.argv = [
        "canonical_rf_loso.py",
        "--data-dir", str(data_dir),
        "--classes", class_choice,
        "--jobs", str(jobs),
    ]
    runpy.run_path(str(ROOT / "scripts" / "canonical_rf_loso.py"),
                   run_name="__main__")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "people")
    p.add_argument("--both", action="store_true",
                   help="also run the six-class benchmark")
    p.add_argument("--jobs", type=int, default=-1)
    args = p.parse_args()

    print("=" * 72)
    print("  Reproducing headline five-class LOSO result")
    print("=" * 72)
    run_canonical("five", args.data_dir, args.jobs)

    if args.both:
        print("\n" + "=" * 72)
        print("  Reproducing six-class LOSO result")
        print("=" * 72)
        run_canonical("six", args.data_dir, args.jobs)


if __name__ == "__main__":
    main()
