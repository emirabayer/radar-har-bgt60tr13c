#!/usr/bin/env python3
"""
T2.10 — Presence-threshold sensitivity sweep.

Reruns the full pipeline (raw CSV → feature extraction → LOSO RF) at
presence-frame thresholds: 20, 30, 40, 50, 60, 80.

Efficiency: all clips are loaded and features extracted ONCE (with no
threshold filter); each threshold level is then evaluated by filtering
the pre-extracted records rather than re-reading the CSVs.

VERIFICATION: the threshold=40 result should be close to T2.6's
drop_absence result (~91.82%).  A deviation >1 pp indicates a bug.

Outputs results/t2_10_presence_threshold_sweep.csv
"""
from __future__ import annotations

import warnings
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
import scipy.stats
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

TASK_DIR    = Path(__file__).resolve().parent
RESULT_PATH = RESULTS_DIR / "t2_10_presence_threshold_sweep.csv"

THRESHOLDS      = [20, 30, 40, 50, 60, 80]
EXCLUDED_ACTION = "squat"

N_TREES     = 600
FS          = 50.0
WINDOW_SIZE = 100
STRIDE      = 25
SPEED_THRESH = 0.05

CHANNELS = ["distance", "azimuth", "elevation", "speed", "x", "y", "z"]
CLIP_AGG_BASES = [
    "speed_max_abs", "speed_std", "speed_impulsiveness", "speed_active_frac",
    "z_range", "z_diff_rms", "elevation_diff_rms", "distance_range",
    "z_dom_freq", "speed_q90",
]

# ── CSV reading ────────────────────────────────────────────────────────────
_ALIASES = {
    "state":     ["state", "presence", "s", "target_state"],
    "distance":  ["distance", "d", "range", "dist"],
    "azimuth":   ["azimuth", "phi", "az"],
    "elevation": ["elevation", "theta", "el", "elev"],
    "speed":     ["speed", "vr", "velocity", "radial_speed"],
    "x": ["x"], "y": ["y"], "z": ["z"],
}


def detect_cols(df_cols):
    lower = {c.lower(): c for c in df_cols}
    m = {}
    for canon, aliases in _ALIASES.items():
        for a in aliases:
            if a.lower() in lower:
                m[canon] = lower[a.lower()]
                break
    missing = [k for k in _ALIASES if k not in m]
    if missing:
        raise ValueError(f"Cannot detect columns: {missing}")
    return m


def read_csv(path):
    df  = pd.read_csv(path)
    col = detect_cols(list(df.columns))
    sig = df[[col[ch] for ch in CHANNELS]].values.astype(np.float64)
    raw = df[col["state"]]
    try:
        state = raw.values.astype(int)
    except (ValueError, TypeError):
        state = (raw.str.strip().str.lower() == "presence").values.astype(int)
    return sig, state


# ── feature helpers (identical to T2.6) ───────────────────────────────────
def _slope(x):
    if len(x) < 2:
        return 0.
    return float(np.polyfit(np.arange(len(x), dtype=float), x, 1)[0])


def _autocorr(x, lag):
    if len(x) <= lag:
        return np.nan
    xc = x - x.mean(); var = np.var(xc)
    if var == 0:
        return 0.
    return float(np.sum(xc[:-lag] * xc[lag:]) / (len(xc) * var))


def _spectral(x, ch):
    xc = x - x.mean(); n = len(xc)
    if n < 2:
        return {f"{ch}_{k}": 0. for k in
                ["dom_freq","dom_mag","spec_centroid","spec_entropy",
                 "band0","band1","band2"]}
    mag  = np.abs(np.fft.rfft(xc))
    freq = np.fft.rfftfreq(n, d=1./FS)
    pw   = mag ** 2
    mag_ndc = mag.copy(); mag_ndc[freq == 0] = 0.
    di = int(np.argmax(mag_ndc))
    tot_mag = mag.sum()
    centroid = float((freq * mag).sum() / tot_mag) if tot_mag > 0 else 0.
    tot_pw = pw.sum()
    if tot_pw > 0:
        pn = pw / tot_pw; pn = pn[pn > 0]
        entropy = float(-np.sum(pn * np.log(pn)))
    else:
        entropy = 0.
    return {
        f"{ch}_dom_freq":      float(freq[di]),
        f"{ch}_dom_mag":       float(mag[di]),
        f"{ch}_spec_centroid": centroid,
        f"{ch}_spec_entropy":  entropy,
        f"{ch}_band0": float(pw[(freq >= 0.)  & (freq < 0.5)].sum()),
        f"{ch}_band1": float(pw[(freq >= 0.5) & (freq < 2.0)].sum()),
        f"{ch}_band2": float(pw[(freq >= 2.0) & (freq < 5.0)].sum()),
    }


def _peaks(x, ch):
    thr = x.mean() + 0.5 * x.std()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pks, _ = find_peaks(x, height=thr, distance=8)
    n = len(pks)
    return {f"{ch}_n_peaks":   float(n),
            f"{ch}_mean_pk_h": float(x[pks].mean()) if n > 0 else 0.}


def _pearson(a, b):
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return 0.
    r = np.corrcoef(a, b)[0, 1]
    return float(r) if np.isfinite(r) else 0.


def extract_window(win, pres_ratio):
    f = {}
    ch_data = {ch: win[:, i] for i, ch in enumerate(CHANNELS)}
    for ch, x in ch_data.items():
        d = np.diff(x)
        f[f"{ch}_mean"]     = float(np.mean(x))
        f[f"{ch}_std"]      = float(np.std(x))
        f[f"{ch}_min"]      = float(np.min(x))
        f[f"{ch}_max"]      = float(np.max(x))
        f[f"{ch}_median"]   = float(np.median(x))
        f[f"{ch}_rms"]      = float(np.sqrt(np.mean(x**2)))
        f[f"{ch}_iqr"]      = float(np.percentile(x,75) - np.percentile(x,25))
        f[f"{ch}_skew"]     = float(scipy.stats.skew(x))     if len(x)>2 else 0.
        f[f"{ch}_kurt"]     = float(scipy.stats.kurtosis(x)) if len(x)>3 else 0.
        f[f"{ch}_range"]    = float(np.max(x) - np.min(x))
        f[f"{ch}_slope"]    = _slope(x)
        f[f"{ch}_diff_std"] = float(np.std(d))               if len(d)>0 else 0.
        f[f"{ch}_diff_rms"] = float(np.sqrt(np.mean(d**2)))  if len(d)>0 else 0.
        xc = x - np.mean(x)
        f[f"{ch}_zcr"] = (float(np.sum(np.diff(np.sign(xc)) != 0) / len(xc))
                          if len(xc)>1 else 0.)
        for lag in [10, 25, 50, 75]:
            f[f"{ch}_ac{lag}"] = _autocorr(x, lag)
        f.update(_spectral(x, ch))
        f.update(_peaks(x, ch))

    spd  = np.abs(ch_data["speed"])
    elev = ch_data["elevation"]
    dist = ch_data["distance"]
    z    = ch_data["z"]
    f["speed_max_abs"]         = float(np.max(spd))
    f["speed_q90"]             = float(np.percentile(spd, 90))
    mu = float(np.mean(spd))
    f["speed_impulsiveness"]   = f["speed_max_abs"] / mu if mu > 0 else 0.
    f["speed_active_frac"]     = float(np.mean(spd > SPEED_THRESH))
    zacc = np.abs(np.diff(np.diff(z)))
    f["z_accel_std"]           = float(np.std(zacc))  if len(zacc)>0 else 0.
    f["z_accel_max"]           = float(np.max(zacc))  if len(zacc)>0 else 0.
    spd_std = float(np.std(ch_data["speed"]))
    f["elev_range_over_speed_std"] = (
        float(np.max(elev) - np.min(elev)) / spd_std if spd_std > 0 else 0.)
    f["corr_speed_elev"]       = _pearson(ch_data["speed"], elev)
    f["corr_speed_dist"]       = _pearson(ch_data["speed"], dist)
    f["presence_ratio"]        = float(pres_ratio)
    return f


def add_clip_agg(win_feats):
    agg = {}
    for base in CLIP_AGG_BASES:
        vals = [wf.get(base, 0.) for wf in win_feats]
        agg[f"clip_max_{base}"]  = float(max(vals))
        agg[f"clip_mean_{base}"] = float(np.mean(vals))
    return [{**wf, **agg} for wf in win_feats]


# ── load ALL clips (no threshold filter) ──────────────────────────────────
def load_all_records():
    """
    Load every clip (n_pres >= 1) from the raw CSV files.
    Returns list of records, each with:
      subject, action, clip_id, n_pres, features (dict)

    The presence threshold is NOT applied here — filtering happens
    externally in the sweep loop, so features are extracted once.
    """
    records = []
    clip_id = 0
    for subj_dir in sorted(DATA_DIR.iterdir()):
        if not subj_dir.is_dir():
            continue
        for act_dir in sorted(subj_dir.iterdir()):
            if not act_dir.is_dir() or act_dir.name == EXCLUDED_ACTION:
                continue
            for csv_path in sorted(act_dir.glob("*.csv")):
                try:
                    sig, state = read_csv(csv_path)
                except Exception:
                    continue

                n_pres = int(np.sum(state == 1))
                if n_pres == 0:
                    continue   # completely absent — skip regardless of threshold

                pres_frames = sig[state == 1]
                pres_ratio  = n_pres / len(state)

                n = len(pres_frames)
                if n < WINDOW_SIZE:
                    windows = [pres_frames]
                else:
                    windows = [pres_frames[s: s + WINDOW_SIZE]
                               for s in range(0, n - WINDOW_SIZE + 1, STRIDE)]

                win_feats = [extract_window(w, pres_ratio) for w in windows]
                win_feats = add_clip_agg(win_feats)

                for wf in win_feats:
                    records.append({
                        "subject":  subj_dir.name,
                        "action":   act_dir.name,
                        "clip_id":  clip_id,
                        "n_pres":   n_pres,
                        "features": wf,
                    })
                clip_id += 1

    return records


# ── LOSO evaluation ────────────────────────────────────────────────────────
def evaluate_rf(records):
    """Standard LOSO clip-level accuracy and macro F1."""
    if not records:
        return float("nan"), float("nan"), 0

    fk = sorted(records[0]["features"].keys())
    X  = np.array([[r["features"].get(k, 0.) for k in fk] for r in records],
                  dtype=np.float64)
    le       = LabelEncoder()
    y        = le.fit_transform([r["action"] for r in records])
    subjects = np.array([r["subject"] for r in records])
    cids     = np.array([r["clip_id"]  for r in records])

    clip_true = {}
    for cid in sorted(set(cids.tolist())):
        idx = np.where(cids == cid)[0][0]
        clip_true[int(cid)] = int(le.transform([records[idx]["action"]])[0])

    n_clips = len(clip_true)
    preds, trues = [], []
    for subj in sorted(set(subjects.tolist())):
        te = subjects == subj; tr = ~te
        sc  = StandardScaler()
        Xtr = np.nan_to_num(sc.fit_transform(X[tr]), nan=0., posinf=0., neginf=0.)
        Xte = np.nan_to_num(sc.transform(X[te]),     nan=0., posinf=0., neginf=0.)
        rf  = RandomForestClassifier(
            n_estimators=N_TREES, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )
        rf.fit(Xtr, y[tr])
        probs = rf.predict_proba(Xte)
        for cid in sorted(set(cids[te].tolist())):
            mask = cids[te] == cid
            preds.append(int(np.argmax(probs[mask].mean(axis=0))))
            trues.append(clip_true[int(cid)])

    acc = float(accuracy_score(trues, preds))
    f1  = float(f1_score(trues, preds, average="macro"))
    return acc, f1, n_clips


# ── main ───────────────────────────────────────────────────────────────────
def main():
    print("Loading ALL clips from raw CSVs (no presence threshold) ...")
    all_records = load_all_records()
    n_total_clips = len({r["clip_id"] for r in all_records})
    print(f"  {n_total_clips} clips loaded (n_pres >= 1), "
          f"{len(all_records)} windows total")

    rows = []
    for thr in THRESHOLDS:
        # filter at clip level: keep all windows of clips that pass threshold
        valid_cids = {r["clip_id"] for r in all_records if r["n_pres"] >= thr}
        filtered   = [r for r in all_records if r["clip_id"] in valid_cids]
        n_clips    = len(valid_cids)

        print(f"\nThreshold={thr:3d} frames:  {n_clips} clips  "
              f"({len(filtered)} windows)  running LOSO ...", flush=True)
        acc, f1, nc = evaluate_rf(filtered)
        rows.append({
            "threshold":  thr,
            "n_clips":    nc,
            "accuracy":   acc,
            "macro_f1":   f1,
        })
        print(f"  → acc={acc*100:.2f}%  macro_f1={f1*100:.2f}%")

    df = pd.DataFrame(rows, columns=["threshold","n_clips","accuracy","macro_f1"])
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    df.to_csv(RESULT_PATH, index=False)

    print("\nPresence-threshold sensitivity sweep (LOSO, RF 600 trees)")
    print("=" * 60)
    print(f"{'Threshold':>10}  {'#Clips':>7}  {'Acc':>8}  {'Macro F1':>8}")
    print("-" * 60)
    for r in rows:
        print(f"{r['threshold']:>10}  {r['n_clips']:>7}  "
              f"{r['accuracy']*100:>7.2f}%  {r['macro_f1']*100:>7.2f}%")
    print("=" * 60)

    # Plateau check: is the accuracy spread across adjacent thresholds small?
    accs = [r["accuracy"] for r in rows]
    spread = (max(accs) - min(accs)) * 100
    idx_40 = next((i for i, r in enumerate(rows) if r["threshold"] == 40), None)

    print(f"\nTotal spread across all thresholds: {spread:.2f} pp")
    if idx_40 is not None:
        acc_40 = rows[idx_40]["accuracy"] * 100
        # Compare against T2.6 drop_absence result (91.82%)
        t26_ref = 91.82
        print(f"At threshold=40: {acc_40:.2f}%  "
              f"(T2.6 drop_absence reference: {t26_ref:.2f}%,  "
              f"diff={acc_40 - t26_ref:+.2f} pp)")
        if abs(acc_40 - t26_ref) > 1.0:
            print("  WARNING: threshold=40 deviates >1 pp from T2.6 reference — "
                  "check feature extraction.")
        else:
            print("  VERIFICATION OK: threshold=40 matches T2.6 reference.")

    if spread < 1.0:
        print(f"\nConclusion: STABLE PLATEAU — accuracy varies by only {spread:.2f} pp")
        print("  40 frames sits in a low-sensitivity plateau.")
        print("  Paper statement: 'accuracy is stable across the threshold range tested;")
        print("  the result is not sensitive to the exact cutoff.'")
    else:
        best = max(rows, key=lambda r: r["accuracy"])
        print(f"\nConclusion: SENSITIVE — spread = {spread:.2f} pp")
        print(f"  Best threshold: {best['threshold']} frames "
              f"({best['accuracy']*100:.2f}%)")
        print("  Consider updating the reported threshold to the sweep optimum.")

    print(f"\nCSV saved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()