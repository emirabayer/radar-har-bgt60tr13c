#!/usr/bin/env python3
"""
t2_2_feature_group_ablation.py  —  T2.2  (corrected: explicit taxonomy-based grouping)

Groups are constructed from the known feature taxonomy defined in Section V.A-B
of the paper, NOT from name-pattern matching.  A verification block runs before
the ablation and will raise an error if the expected feature names don't exactly
match the loaded dataset.  Fix any mismatches there, not in the pattern lists.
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


import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler



TASK_DIR    = Path(__file__).resolve().parent
ROOT_DIR    = TASK_DIR.parent
RESULT_PATH = RESULTS_DIR / "t2_2_feature_group_ablation.csv"
LOO_PATH    = RESULTS_DIR / "t2_2_leave_one_group_out.csv"     # A1: order-independent
INDIV_PATH  = RESULTS_DIR / "t2_2_individual_group.csv"        # A4: each group alone

N_TREES = 600   # matches the reported RF configuration

# ---------------------------------------------------------------------------
# Ground-truth feature taxonomy (Section V.A–B)
#
# Built from the known channel names and per-channel suffix sets.
# Edit ONLY if your feature-extraction code uses different suffix names.
# ---------------------------------------------------------------------------

CHANNELS = ["azimuth", "distance", "elevation", "speed", "x", "y", "z"]

_STAT_SFXS = [
    "mean", "std", "min", "max", "median", "rms", "iqr",
    "skew", "kurt", "range", "slope", "diff_std", "diff_rms",
]  # 13 per channel × 7 = 91

_TEMP_SFXS = ["zcr", "ac10", "ac25", "ac50", "ac75"]          # 5 × 7 = 35
_SPEC_SFXS = [
    "dom_freq", "dom_mag", "spec_centroid", "spec_entropy",
    "band0", "band1", "band2",
]  # 7 × 7 = 49
_PEAK_SFXS = ["n_peaks", "mean_pk_h"]                          # 2 × 7 = 14

# Activity-specific (10 features) — Section V.A
_ACTV_FEATS = [
    "speed_max_abs",            # |vr|_max (window-level)
    "speed_q90",                # 90th percentile of |vr|
    "speed_impulsiveness",      # |vr|_max / mean(|vr|)
    "speed_active_frac",        # fraction with |vr| > 0.05 m/s
    "z_accel_std",              # std of absolute second difference of z
    "z_accel_max",              # max of absolute second difference of z
    "elev_range_over_speed_std",# elevation range / speed std
    "corr_speed_elev",          # Pearson vr–theta
    "corr_speed_dist",          # Pearson vr–d
    "presence_ratio",           # clip-level presence ratio
]

# Clip-level aggregate features (20) — Section V.B
# max and mean over windows for each of 10 base features
_CLIP_BASES = [
    "speed_max_abs", "speed_std", "speed_impulsiveness",
    "speed_active_frac", "z_range", "z_diff_rms",
    "elevation_diff_rms", "distance_range", "z_dom_freq", "speed_q90",
]
_CLIP_FEATS = (
    [f"clip_max_{b}"  for b in _CLIP_BASES] +
    [f"clip_mean_{b}" for b in _CLIP_BASES]
)

# Assemble ordered groups (ablation adds them in this order)
FEATURE_GROUPS: dict[str, list[str]] = {
    "statistical":       [f"{ch}_{s}" for ch in CHANNELS for s in _STAT_SFXS],
    "temporal":          [f"{ch}_{s}" for ch in CHANNELS for s in _TEMP_SFXS],
    "spectral":          [f"{ch}_{s}" for ch in CHANNELS for s in _SPEC_SFXS],
    "peak":              [f"{ch}_{s}" for ch in CHANNELS for s in _PEAK_SFXS],
    "activity_specific": _ACTV_FEATS,
    "clip_aggregate":    _CLIP_FEATS,
}

ABLATION_ORDER = list(FEATURE_GROUPS.keys())

# Expected group sizes (from Section V.A–B) — used in verification
EXPECTED_SIZES = {
    "statistical": 91, "temporal": 35, "spectral": 49,
    "peak": 14, "activity_specific": 10, "clip_aggregate": 20,
}


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_groups(all_keys: list[str]) -> None:
    all_keys_set = set(all_keys)
    assigned: set[str] = set()
    errors = []

    print("\nFeature group verification:")
    print("=" * 60)
    for grp, feats in FEATURE_GROUPS.items():
        missing_from_data = [f for f in feats if f not in all_keys_set]
        duplicates        = [f for f in feats if f in assigned]
        assigned.update(feats)
        size_ok = len(feats) == EXPECTED_SIZES[grp]
        status  = "✓" if (not missing_from_data and not duplicates and size_ok) else "✗"
        print(f"  {status} {grp:<20s}  expected={EXPECTED_SIZES[grp]:3d}  "
              f"actual={len(feats):3d}")
        if not size_ok:
            errors.append(f"{grp}: expected {EXPECTED_SIZES[grp]}, got {len(feats)}")
        if missing_from_data:
            errors.append(f"{grp}: features not found in data: {missing_from_data}")
        if duplicates:
            errors.append(f"{grp}: duplicate assignments: {duplicates}")

    unassigned = all_keys_set - assigned
    extra      = assigned - all_keys_set
    print(f"  Total assigned: {len(assigned)} / {len(all_keys_set)}")
    if unassigned:
        errors.append(f"Unassigned features in data: {sorted(unassigned)}")
        print(f"  Features in data not in any group ({len(unassigned)}): "
              f"{sorted(unassigned)}")
    if extra:
        errors.append(f"Group features not in data: {sorted(extra)}")
        print(f"  Group features not in data ({len(extra)}): {sorted(extra)}")
    print("=" * 60)

    if errors:
        print("\nVERIFICATION FAILED — fix FEATURE_GROUPS before running ablation:")
        for e in errors:
            print(f"  • {e}")
        raise SystemExit(1)
    print("  All groups verified. Proceeding.\n")


# ---------------------------------------------------------------------------
# LOSO evaluation (identical protocol to T2.1)
# ---------------------------------------------------------------------------

def evaluate_rf(feat_keys: list[str], records: list) -> tuple[float, float]:
    X = np.array(
        [[r["features"][k] for k in feat_keys] for r in records],
        dtype=np.float64,
    )
    le       = LabelEncoder()
    y        = le.fit_transform([r["action"] for r in records])
    subjects = np.array([r["subject"] for r in records])
    clip_ids  = np.array([r["clip_id"]  for r in records])

    clip_true: dict[int, int] = {}
    for cid in sorted(set(clip_ids.tolist())):
        idx = np.where(clip_ids == cid)[0][0]
        clip_true[int(cid)] = int(le.transform([records[idx]["action"]])[0])

    preds, trues = [], []
    for subj in sorted(set(subjects.tolist())):
        test_mask  = subjects == subj
        train_mask = ~test_mask

        X_train = X[train_mask].copy()
        X_test  = X[test_mask].copy()
        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test  = np.nan_to_num(X_test,  nan=0.0, posinf=0.0, neginf=0.0)

        model = RandomForestClassifier(
            n_estimators=N_TREES,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y[train_mask])
        probs = model.predict_proba(X_test)

        for cid in sorted(set(clip_ids[test_mask].tolist())):
            mask = clip_ids[test_mask] == cid
            preds.append(int(np.argmax(probs[mask].mean(axis=0))))
            trues.append(clip_true[int(cid)])

    acc = accuracy_score(trues, preds)
    f1  = f1_score(trues, preds, average="macro")
    return float(acc), float(f1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    records  = hc.load_dataset(str(DATA_DIR))
    if not records:
        raise RuntimeError(f"No records found under {DATA_DIR}")

    all_keys = sorted(records[0]["features"].keys())
    print(f"Total features loaded: {len(all_keys)}")

    verify_groups(all_keys)    # hard-stops if groups don't match data

    # Cumulative ablation
    cumulative: list[str] = []
    rows = []

    for step, grp in enumerate(ABLATION_ORDER, 1):
        cumulative = cumulative + FEATURE_GROUPS[grp]
        n_feats    = len(cumulative)
        label      = " + ".join(ABLATION_ORDER[:step])
        print(f"Step {step}: '{label}' ({n_feats} features) ...", flush=True)
        acc, f1 = evaluate_rf(cumulative, records)
        rows.append({
            "step": step, "groups": label, "n_features": n_feats,
            "accuracy": acc, "macro_f1": f1,
        })
        print(f"         → acc={acc*100:.2f}%  macro_f1={f1*100:.2f}%")

    df = pd.DataFrame(rows, columns=["step", "groups", "n_features", "accuracy", "macro_f1"])
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    df.to_csv(RESULT_PATH, index=False)

    print("\nFeature-group cumulative ablation (LOSO, RF 600 trees)")
    print("=" * 80)
    print(f"{'St':>2}  {'Groups':<48}  {'#Feat':>5}  {'Acc':>8}  {'Macro F1':>8}")
    print("-" * 80)
    for r in rows:
        print(f"{r['step']:>2}  {r['groups']:<48}  {r['n_features']:>5}  "
              f"{r['accuracy']*100:>7.2f}%  {r['macro_f1']*100:>7.2f}%")
    print("=" * 80)
    print(f"\nCSV saved to: {RESULT_PATH}")

    # ── (A1) Leave-one-group-out: full 219 MINUS one group ────────────────
    print("\nLeave-one-group-out ablation (order-independent):", flush=True)
    acc_full, f1_full = evaluate_rf(all_keys, records)
    print(f"  full 219-dim baseline: acc={acc_full*100:.2f}%  f1={f1_full*100:.2f}%")
    loo_rows = [{"removed_group": "(none) full baseline", "n_features": len(all_keys),
                 "accuracy": acc_full, "macro_f1": f1_full, "delta_acc_pp": 0.0}]
    for grp in ABLATION_ORDER:
        gset = set(FEATURE_GROUPS[grp])
        keys = [k for k in all_keys if k not in gset]
        acc, f1 = evaluate_rf(keys, records)
        d = (acc - acc_full) * 100
        loo_rows.append({"removed_group": grp, "n_features": len(keys),
                         "accuracy": acc, "macro_f1": f1, "delta_acc_pp": d})
        print(f"  minus {grp:<18s} ({len(keys)} feat): acc={acc*100:.2f}%  "
              f"f1={f1*100:.2f}%  Δ={d:+.2f}pp", flush=True)
    pd.DataFrame(loo_rows,
                 columns=["removed_group", "n_features", "accuracy", "macro_f1", "delta_acc_pp"]
                 ).to_csv(LOO_PATH, index=False)
    print(f"CSV saved to: {LOO_PATH}")

    # ── (A4) Individual-group-only: each group evaluated alone ────────────
    print("\nIndividual-group-only ablation (each group alone):", flush=True)
    indiv_rows = []
    for grp in ABLATION_ORDER:
        keys = list(FEATURE_GROUPS[grp])
        acc, f1 = evaluate_rf(keys, records)
        indiv_rows.append({"group": grp, "n_features": len(keys),
                           "accuracy": acc, "macro_f1": f1})
        print(f"  {grp:<18s} ({len(keys)} feat): acc={acc*100:.2f}%  f1={f1*100:.2f}%",
              flush=True)
    pd.DataFrame(indiv_rows, columns=["group", "n_features", "accuracy", "macro_f1"]
                 ).to_csv(INDIV_PATH, index=False)
    print(f"CSV saved to: {INDIV_PATH}")


if __name__ == "__main__":
    main()