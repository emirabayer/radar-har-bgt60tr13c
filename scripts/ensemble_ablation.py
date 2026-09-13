#!/usr/bin/env python3
"""Four-model ensemble-ablation study (LOSO, all 15 model subsets).

Fits LightGBM, XGBoost, Random Forest and Extra Trees once per LOSO fold, then
post-hoc evaluates every non-empty subset (4 singles, 6 pairs, 4 triples, 1 full
ensemble) using clip-level probability averaging. Reproduces the ensemble-ablation
table showing that a single Random Forest matches or exceeds the full ensemble.

This is the study behind the "we report Random Forest as primary" claim — it is
NOT the headline accuracy run (see scripts/canonical_rf_loso.py for that).

Example:
    python scripts/ensemble_ablation.py --data-dir data/people --classes five
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

from radar_har import (MODEL_KEYS, PipelineConfig, load_dataset,  # noqa: E402
                       run_loso_ablation, set_global_seed)
from radar_har.config import FIVE_CLASS_EXCLUDE, SIX_CLASS_EXCLUDE  # noqa: E402


def print_ablation_table(results: dict) -> None:
    print("\n" + "=" * 72)
    print("  ABLATION RESULTS — LOSO CLIP ACCURACY & MACRO F1")
    print("=" * 72)
    print(f'  {"Subset":<42}  {"Acc (%)":>8}  {"Macro F1 (%)":>12}')
    print("  " + "-" * 64)
    groups = [
        ("Single models", [k for k in results if len(k) == 1]),
        ("Two-model pairs", [k for k in results if len(k) == 2]),
        ("Three-model triples", [k for k in results if len(k) == 3]),
        ("Full four-model ensemble", [k for k in results if len(k) == 4]),
    ]
    for group_name, keys in groups:
        print(f"\n  [{group_name}]")
        for k in sorted(keys, key=lambda x: results[x]["acc"], reverse=True):
            r = results[k]
            suffix = "  <-- REPORTED RESULT" if len(k) == 4 else ""
            print(f'  {r["label"]:<42}  {r["acc"] * 100:>8.2f}  '
                  f'{r["f1"] * 100:>12.2f}{suffix}')
    print("\n" + "=" * 72 + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "people")
    p.add_argument("--classes", choices=["five", "six"], default="five")
    p.add_argument("--jobs", type=int, default=-1)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed()
    exclude = FIVE_CLASS_EXCLUDE if args.classes == "five" else SIX_CLASS_EXCLUDE
    cfg = PipelineConfig().with_(
        data_dir=args.data_dir, exclude_classes=tuple(exclude), n_jobs=args.jobs)

    print(f"Data    : {cfg.data_dir}")
    print(f"Classes : {cfg.actions}\n")

    records = load_dataset(cfg)
    if not records:
        sys.exit(f"No records — check --data-dir ({args.data_dir}).")

    results, le, _ = run_loso_ablation(records, cfg)
    print_ablation_table(results)

    full_key = tuple(MODEL_KEYS)
    r = results[full_key]
    print("Full ensemble — per-class breakdown:")
    print(classification_report(r["y_true"], r["y_pred"], target_names=le.classes_))


if __name__ == "__main__":
    main()
