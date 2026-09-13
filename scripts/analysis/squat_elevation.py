#!/usr/bin/env python3
"""
T2.7 — Full 17-subject squat vs. jump elevation-range analysis.

Extends the 4-subject Table VI to all 17 subjects.
Computes per-subject:
  - Median elevation range across squat clips
  - Median elevation range across jump clips
  - Ratio (squat / jump) — >1 means squat has larger excursion → separable
  - Stand-still elevation std (noise floor proxy, presence frames only)
  - Normalised ranges: range / noise_floor (SNR interpretation)
  - Normalised ratio

Reports whether normalisation recovers separability for shallow-squat subjects
and whether the dispersion across subjects is reduced.
"""
from __future__ import annotations

from pathlib import Path

import os
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
DATA_DIR = Path(os.environ.get("RADAR_HAR_DATA", str(REPO_ROOT / "data" / "people")))
RESULTS_DIR = REPO_ROOT / "results"
PRIVATE_MAP = REPO_ROOT / "prev_code" / "SUBJECT_ID_MAP.PRIVATE.csv"
from radar_har import legacy as hc

from collections import defaultdict

import numpy as np
import pandas as pd

TASK_DIR    = Path(__file__).resolve().parent
RESULT_PATH = RESULTS_DIR / "t2_7_squat_elevation.csv"

MIN_PRES = 10   # minimum presence frames to include a clip


_ALIASES = {
    "state":     ["state", "presence", "s", "target_state"],
    "elevation": ["elevation", "theta", "el", "elev"],
}


def detect_cols(df_cols):
    lower = {c.lower(): c for c in df_cols}
    m = {}
    for canon, aliases in _ALIASES.items():
        for a in aliases:
            if a.lower() in lower:
                m[canon] = lower[a.lower()]
                break
    return m


def elev_stats(path):
    try:
        df  = pd.read_csv(path)
        col = detect_cols(list(df.columns))
        if "state" not in col or "elevation" not in col:
            return None, None

        raw = df[col["state"]]
        try:
            state = raw.values.astype(int)
        except (ValueError, TypeError):
            state = (raw.str.strip().str.lower() == "presence").values.astype(int)

        elev = df[col["elevation"]].values.astype(float)
        pres = elev[state == 1]
        if len(pres) < MIN_PRES:
            return None, None
        return float(np.max(pres) - np.min(pres)), float(np.std(pres))
    except Exception:
        return None, None


def load_class(action):
    """Returns {subject: [clip_elevation_range, ...]}."""
    data = defaultdict(list)
    for subj_dir in sorted(DATA_DIR.iterdir()):
        if not subj_dir.is_dir():
            continue
        act_dir = subj_dir / action
        if not act_dir.is_dir():
            continue
        for csv_path in sorted(act_dir.glob("*.csv")):
            r, _ = elev_stats(csv_path)
            if r is not None:
                data[subj_dir.name].append(r)
    return data


def load_noise_floor():
    """Per-subject median elevation std during stand_still presence frames."""
    noise = {}
    for subj_dir in sorted(DATA_DIR.iterdir()):
        if not subj_dir.is_dir():
            continue
        ss_dir = subj_dir / "stand_still"
        if not ss_dir.is_dir():
            continue
        stds = []
        for csv_path in sorted(ss_dir.glob("*.csv")):
            _, s = elev_stats(csv_path)
            if s is not None:
                stds.append(s)
        if stds:
            noise[subj_dir.name] = float(np.median(stds))
    return noise


def main():
    print("Loading squat, jump, stand_still elevation data ...\n")
    squat_data = load_class("squat")
    jump_data  = load_class("jump")
    noise      = load_noise_floor()

    subjects = sorted(set(squat_data) | set(jump_data))
    rows = []

    for subj in subjects:
        sq_clips = squat_data.get(subj, [])
        jm_clips = jump_data.get(subj,  [])

        if not sq_clips or not jm_clips:
            print(f"  [{subj}] missing squat or jump clips — skipping")
            continue

        sq_med = float(np.median(sq_clips))
        jm_med = float(np.median(jm_clips))
        ratio  = sq_med / jm_med if jm_med > 0 else float("nan")
        nf     = noise.get(subj, float("nan"))

        norm_sq    = sq_med / nf if nf > 0 else float("nan")
        norm_jm    = jm_med / nf if nf > 0 else float("nan")
        norm_ratio = norm_sq / norm_jm if norm_jm > 0 else float("nan")

        rows.append({
            "subject":         subj,
            "n_squat_clips":   len(sq_clips),
            "n_jump_clips":    len(jm_clips),
            "squat_range_med": round(sq_med, 2),
            "jump_range_med":  round(jm_med, 2),
            "ratio":           round(ratio, 2),
            "noise_floor_std": round(nf, 2),
            "norm_squat":      round(norm_sq, 1),
            "norm_jump":       round(norm_jm, 1),
            "norm_ratio":      round(norm_ratio, 2),
        })

    df = pd.DataFrame(rows, columns=[
        "subject","n_squat_clips","n_jump_clips",
        "squat_range_med","jump_range_med","ratio",
        "noise_floor_std","norm_squat","norm_jump","norm_ratio",
    ])
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    df.to_csv(RESULT_PATH, index=False)

    print("Full 17-subject elevation-range analysis")
    print("=" * 95)
    hdr = f"{'Subject':<14}  {'Squat°':>7}  {'Jump°':>6}  {'Ratio':>6}  "
    hdr += f"{'NF std°':>7}  {'Norm Sq':>7}  {'Norm Jm':>7}  {'Norm R':>6}  Sep"
    print(hdr); print("-" * 95)
    for r in rows:
        sep = "✓" if r["ratio"] >= 1.5 else ("~" if r["ratio"] >= 1.1 else "✗")
        print(f"{r['subject']:<14}  {r['squat_range_med']:>7.2f}  "
              f"{r['jump_range_med']:>6.2f}  {r['ratio']:>6.2f}  "
              f"{r['noise_floor_std']:>7.2f}  {r['norm_squat']:>7.1f}  "
              f"{r['norm_jump']:>7.1f}  {r['norm_ratio']:>6.2f}  {sep}")
    print("=" * 95)

    ratios      = [r["ratio"]      for r in rows if np.isfinite(r["ratio"])]
    norm_ratios = [r["norm_ratio"] for r in rows if np.isfinite(r["norm_ratio"])]

    n_good     = sum(1 for r in ratios if r >= 1.5)
    n_marginal = sum(1 for r in ratios if 1.1 <= r < 1.5)
    n_bad      = sum(1 for r in ratios if r < 1.1)

    print(f"\nRaw ratio:   ≥1.5={n_good}  1.1–1.5={n_marginal}  <1.1={n_bad}  "
          f"out of {len(ratios)} subjects")
    print(f"  range {min(ratios):.2f}–{max(ratios):.2f},  "
          f"median {np.median(ratios):.2f},  std {np.std(ratios):.2f}")

    if norm_ratios:
        n_good_n     = sum(1 for r in norm_ratios if r >= 1.5)
        n_marginal_n = sum(1 for r in norm_ratios if 1.1 <= r < 1.5)
        n_bad_n      = sum(1 for r in norm_ratios if r < 1.1)
        print(f"\nNorm ratio:  ≥1.5={n_good_n}  1.1–1.5={n_marginal_n}  <1.1={n_bad_n}")
        print(f"  range {min(norm_ratios):.2f}–{max(norm_ratios):.2f},  "
              f"median {np.median(norm_ratios):.2f},  std {np.std(norm_ratios):.2f}")
        std_raw  = np.std(ratios)
        std_norm = np.std(norm_ratios)
        if std_norm < std_raw:
            print(f"  Normalisation reduces cross-subject spread "
                  f"({std_raw:.2f} → {std_norm:.2f}): helps separability.")
        else:
            print(f"  Normalisation does not reduce spread "
                  f"({std_raw:.2f} → {std_norm:.2f}): does not recover separability.")

    print(f"\nCSV saved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()