#!/usr/bin/env python3
from __future__ import annotations

import os
import re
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
ROOT_DIR    = TASK_DIR.parent                 # prev_code/  (people/ and results/ live here)
RESULT_PATH = RESULTS_DIR / "t2_4_position_confound.csv"

N_TREES = 600  # matches the reported RF configuration

# Six raw position channels mean-centered per-clip in condition (iv).
POSITION_CHANNELS = ("distance", "azimuth", "elevation", "x", "y", "z")
# Six static absolute-location features (condition v): one per-channel mean.
STATIC_MEAN_KEYS  = frozenset(f"{ch}_mean" for ch in POSITION_CHANNELS)

# ---------------------------------------------------------------------------
# Position-channel token set.
#
# A feature key is classified as "position-derived" if, when the key is
# split on underscores/hyphens/dots, ANY resulting token exactly matches
# one of the entries below (case-insensitive).
#
# BGT60TR13C tracker channels:
#   position : d (range/distance), phi (azimuth), theta (elevation)
#   motion   : vr (radial velocity)
#   signal   : s (signal strength / SNR)
#
# EDIT THIS SET if the diagnostic shows mis-classified features.
# ---------------------------------------------------------------------------
POSITION_CHANNEL_TOKENS: frozenset[str] = frozenset([
    "distance",
    "azimuth", "phi", "az",
    "elevation", "theta", "elev", "el",
    "x", "y", "z",   # Cartesian coords derived from d/phi/theta
])


def is_position_feature(key: str) -> bool:
    """
    True if the feature key appears to derive from d, phi, or theta.
    Uses exact token matching after splitting on delimiters to avoid
    false positives from substrings (e.g. 'std' would not match 'd').
    """
    tokens = frozenset(re.split(r"[_\-\.]+", key.lower()))
    return bool(tokens & POSITION_CHANNEL_TOKENS)


# ---------------------------------------------------------------------------
# Condition (iv) loader: identical to hc.load_dataset(), except each clip's
# six position channels are mean-centered over its OWN presence frames BEFORE
# feature extraction. Speed and all non-position channels are left untouched.
# This removes absolute per-clip location while preserving within-clip motion
# shape (variance, range, slope, spectral content, autocorrelation), since
# differences and ranges are invariant to a per-clip additive shift.
# ---------------------------------------------------------------------------

def load_dataset_centered(data_dir: str, center_channels=POSITION_CHANNELS) -> list:
    records = []
    clip_id = 0
    for person_dir in sorted(os.listdir(data_dir)):
        person_path = os.path.join(data_dir, person_dir)
        if not os.path.isdir(person_path):
            continue
        for action in hc.ACTIONS:
            act_path = os.path.join(person_path, action)
            if not os.path.isdir(act_path):
                continue
            for fname in sorted(os.listdir(act_path)):
                if not fname.lower().endswith(".csv"):
                    continue
                df = pd.read_csv(os.path.join(act_path, fname))
                if not hc.quality_ok(df):
                    continue

                pres_df = (df[df["state"] == "presence"].reset_index(drop=True)
                           if "state" in df.columns else df.reset_index(drop=True))
                pres_ratio = len(pres_df) / len(df)

                pres_df = pres_df.copy()
                for ch in center_channels:                 # per-clip mean-centering
                    if ch in pres_df.columns:
                        col = pres_df[ch].values.astype(np.float64)
                        pres_df[ch] = col - col.mean()

                windows   = hc.get_windows(pres_df)
                win_feats = [hc.extract_features(w, pres_ratio) for w in windows]

                clip_agg = {}
                for k in hc.CLIP_AGG_KEYS:
                    if k in win_feats[0]:
                        vals = [f[k] for f in win_feats]
                        clip_agg[f"clip_max_{k}"]  = float(max(vals))
                        clip_agg[f"clip_mean_{k}"] = float(np.mean(vals))

                for wf in win_feats:
                    records.append({
                        "subject":  person_dir,
                        "action":   action,
                        "clip_id":  clip_id,
                        "features": {**wf, **clip_agg},
                    })
                clip_id += 1
    return records


# ---------------------------------------------------------------------------
# LOSO evaluation (identical protocol to T2.1)
# ---------------------------------------------------------------------------

def evaluate_rf(feat_keys: list[str], records: list):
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
    records = hc.load_dataset(str(DATA_DIR))
    if not records:
        raise RuntimeError(f"No records found under {DATA_DIR}")

    all_keys = sorted(records[0]["features"].keys())
    total    = len(all_keys)

    # --- classify features -------------------------------------------------
    pos_keys   = [k for k in all_keys if     is_position_feature(k)]
    other_keys = [k for k in all_keys if not is_position_feature(k)]

    print(f"\nTotal features:    {total}")
    print(f"Position (d/phi/theta): {len(pos_keys)}")
    print(f"Non-position:           {len(other_keys)}")

    print(f"\nPosition features ({len(pos_keys)})  *** VERIFY THIS LIST ***")
    print("-" * 50)
    for k in pos_keys:
        print(f"  {k}")

    print(f"\nNon-position features (first 20 of {len(other_keys)}):")
    print("-" * 50)
    for k in other_keys[:20]:
        print(f"  {k}")
    if len(other_keys) > 20:
        print(f"  ... and {len(other_keys) - 20} more")

    print("\nIf the split looks wrong, edit POSITION_CHANNEL_TOKENS and re-run.\n")

    if not pos_keys:
        raise RuntimeError(
            "No position features identified — check POSITION_CHANNEL_TOKENS "
            "against your actual feature naming convention."
        )

    # --- feature subsets for the six conditions ---------------------------
    static_mean_keys = [k for k in all_keys if k in STATIC_MEAN_KEYS]      # (v)   6
    dynamic_pos_keys = [k for k in pos_keys if k not in STATIC_MEAN_KEYS]  # (vi) 170

    print(f"\nStatic-mean features (condition v, {len(static_mean_keys)}): {static_mean_keys}")
    print(f"Dynamic position features (condition vi): {len(dynamic_pos_keys)}")
    assert len(static_mean_keys) == 6, static_mean_keys
    assert len(dynamic_pos_keys) == len(pos_keys) - 6

    # Condition (iv) needs the six position channels mean-centered per clip.
    print("\nLoading per-clip centered dataset for condition (iv) ...", flush=True)
    records_centered = load_dataset_centered(str(DATA_DIR))
    assert len(records_centered) == len(records), (len(records_centered), len(records))

    # --- six LOSO conditions ----------------------------------------------
    # (i)-(iii) are unchanged from the published Table XI.
    # (iv)  full 219-dim feature set recomputed on per-clip mean-centered
    #       position channels (absolute location removed, motion shape kept).
    # (v)   the six static per-channel means only ("where in the room").
    # (vi)  the complementary 170 position features (motion-derived only).
    conditions = [
        ("(i)  full 219-dim baseline",        all_keys,         records,          "all features"),
        ("(ii) position removed",             other_keys,       records,          "d/phi/theta features excluded"),
        ("(iii) position only",               pos_keys,         records,          "only d/phi/theta features"),
        ("(iv) per-clip centered position",   all_keys,         records_centered, "6 position channels mean-centered per clip"),
        ("(v)  static absolute-location only", static_mean_keys, records,          "per-clip mean of d/phi/theta/x/y/z only"),
        ("(vi) dynamic position-change only", dynamic_pos_keys, records,          "position features minus the 6 static means"),
    ]

    rows = []
    for label, keys, recset, note in conditions:
        print(f"Evaluating {label}  [{note}, {len(keys)} features] ...", flush=True)
        acc, f1 = evaluate_rf(keys, recset)
        rows.append({
            "condition":  label.strip(),
            "note":       note,
            "n_features": len(keys),
            "accuracy":   acc,
            "macro_f1":   f1,
        })
        print(f"  → acc={acc * 100:.2f}%  macro_f1={f1 * 100:.2f}%")

    # --- save and summarise -----------------------------------------------
    df = pd.DataFrame(rows, columns=[
        "condition", "note", "n_features", "accuracy", "macro_f1"
    ])
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    df.to_csv(RESULT_PATH, index=False)

    base = rows[0]["accuracy"]
    print("\nPosition confound test (LOSO, RF 600 trees)")
    print("=" * 86)
    print(f"{'Condition':<34}  {'#Feat':>5}  {'Acc':>8}  {'Macro F1':>8}  {'vs base':>8}")
    print("-" * 86)
    for r in rows:
        print(f"{r['condition']:<34}  {r['n_features']:>5}  "
              f"{r['accuracy'] * 100:>7.2f}%  {r['macro_f1'] * 100:>7.2f}%  "
              f"{(r['accuracy'] - base) * 100:>+7.2f}")
    print("=" * 86)

    print(f"\nCSV saved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()