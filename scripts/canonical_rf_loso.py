#!/usr/bin/env python3
"""Canonical single-Random-Forest LOSO pipeline — HEADLINE RESULT.

Runs the deployed configuration (600 trees, min_samples_leaf=2,
class_weight='balanced', seed=42) on the 219-dim feature set with a per-fold
StandardScaler, and regenerates from one canonical prediction file:

  * the main LOSO results table (per-class P/R/F1 + overall/macro/per-fold), and
  * the row-normalized confusion-matrix figure.

Five-class (squat excluded) reproduces the paper's 91.59% headline accuracy;
``--classes six`` reproduces the 82.23% six-class result.

Example:
    python scripts/canonical_rf_loso.py --data-dir data/people --classes five
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make ``src/`` importable without an install step.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radar_har import (PipelineConfig, load_dataset, run_canonical_rf_loso,  # noqa: E402
                       set_global_seed)
from radar_har.config import FIVE_CLASS_EXCLUDE, SIX_CLASS_EXCLUDE  # noqa: E402
from radar_har.reporting import (clip_metrics, print_results_table,  # noqa: E402
                                 save_confusion_matrix)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "people",
                   help="Directory of <subject>/<action>/<clip>.csv (default: data/people)")
    p.add_argument("--classes", choices=["five", "six"], default="five",
                   help="five = exclude squat (headline); six = all classes")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results",
                   help="Where to write predictions CSV and the figure")
    p.add_argument("--jobs", type=int, default=-1,
                   help="n_jobs for the Random Forest (use 1 for strict determinism)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed()

    exclude = FIVE_CLASS_EXCLUDE if args.classes == "five" else SIX_CLASS_EXCLUDE
    cfg = PipelineConfig().with_(
        data_dir=args.data_dir, exclude_classes=tuple(exclude), n_jobs=args.jobs)

    import sklearn
    print(f"scikit-learn {sklearn.__version__}")
    print(f"classes={args.classes}  ->  actions = {cfg.actions}\n")

    records = load_dataset(cfg)
    if not records:
        sys.exit(f"No records — check --data-dir ({args.data_dir}).")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    tag = args.classes  # "five" / "six"
    pred_csv = args.results_dir / f"canonical_rf_predictions_{tag}class.csv"
    fig_out = args.results_dir / f"confusion_matrix_{tag}class.png"

    df, le = run_canonical_rf_loso(records, cfg, str(pred_csv))
    classes = list(le.classes_)

    m = clip_metrics(df, classes)
    n_cls = len(classes)
    print_results_table(m, f"CANONICAL RF — {n_cls}-CLASS LOSO  (main results table)")

    save_confusion_matrix(df, classes, fig_out,
                          f"Random Forest — {n_cls}-class LOSO")
    print(f"Canonical predictions  → {pred_csv}")


if __name__ == "__main__":
    main()
