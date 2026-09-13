#!/usr/bin/env python3
"""
T2.6 — Presence-frame timing validity test.

Compares two preprocessing pipelines:
  (A) drop_absence: keep only presence frames — the current pipeline.
      Signal is non-uniform in time; FFT bins and autocorrelation lags
      do not correspond to fixed real-time intervals.
  (B) zero_hold: absence frames are forward-filled from the last presence
      frame (zeros before the first presence frame), preserving the uniform
      50 Hz time grid.

Both pipelines apply the same 219-d feature extraction, windowing
(100 frames, stride 25), and LOSO protocol.

VERIFICATION: Pipeline (A) should reproduce ~91.59%. A deviation >1 pp
means the feature-extraction code does not match hc.load_dataset(); fix
before trusting the (B) result.

LAG HANDLING (current drop_absence pipeline):
  Autocorrelation at lag L requires len(signal) > L. For windows with
  fewer frames than L (e.g. clips with 40–74 presence frames give a single
  window shorter than 75 frames, making lag-75 undefined), the function
  returns NaN. NaNs are replaced with 0.0 by StandardScaler — same as
  the NaN/Inf → 0 handling documented in Section V.C.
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
RESULT_PATH = RESULTS_DIR / "t2_6_presence_timing.csv"

N_TREES         = 600
FS              = 50.0   # Hz
WINDOW_SIZE     = 100
STRIDE          = 25
MIN_PRES_FRAMES = 40
SPEED_THRESH    = 0.05   # m/s  (speed_active_frac threshold)
EXCLUDED_ACTION = "squat"

CHANNELS = ["distance", "azimuth", "elevation", "speed", "x", "y", "z"]

CLIP_AGG_BASES = [
    "speed_max_abs", "speed_std", "speed_impulsiveness", "speed_active_frac",
    "z_range", "z_diff_rms", "elevation_diff_rms", "distance_range",
    "z_dom_freq", "speed_q90",
]

# ── CSV column detection ──────────────────────────────────────────────────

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
    mapping = {}
    for canon, aliases in _ALIASES.items():
        for a in aliases:
            if a.lower() in lower:
                mapping[canon] = lower[a.lower()]
                break
    missing = [k for k in _ALIASES if k not in mapping]
    if missing:
        raise ValueError(f"Cannot detect columns {missing}. Available: {list(df_cols)}")
    return mapping


def read_csv(path):
    """Returns (signal [N,7], state [N]) from a raw clip CSV."""
    df  = pd.read_csv(path)
    col = detect_cols(list(df.columns))
    sig = df[[col[ch] for ch in CHANNELS]].values.astype(np.float64)

    raw = df[col["state"]]
    try:
        state = raw.values.astype(int)
    except (ValueError, TypeError):
        state = (raw.str.strip().str.lower() == "presence").values.astype(int)

    return sig, state


# ── Preprocessing ─────────────────────────────────────────────────────────

def preprocess_drop(sig, state):
    return sig[state == 1]


def preprocess_zerohold(sig, state):
    out  = sig.copy()
    last = None
    for i, s in enumerate(state):
        if s == 1:
            last = sig[i]
        else:
            out[i] = last if last is not None else np.zeros(sig.shape[1])
    return out


# ── Feature helpers ───────────────────────────────────────────────────────

def _slope(x):
    if len(x) < 2:
        return 0.
    t = np.arange(len(x), dtype=float)
    return float(np.polyfit(t, x, 1)[0])


def _autocorr(x, lag):
    if len(x) <= lag:
        return np.nan      # NaN → 0 after StandardScaler (documented above)
    xc  = x - x.mean()
    var = np.var(xc)
    if var == 0:
        return 0.
    return float(np.sum(xc[:-lag] * xc[lag:]) / (len(xc) * var))


def _spectral(x, ch):
    xc = x - x.mean()
    n  = len(xc)
    if n < 2:
        return {f"{ch}_{k}": 0. for k in
                ["dom_freq","dom_mag","spec_centroid","spec_entropy","band0","band1","band2"]}
    mag  = np.abs(np.fft.rfft(xc))
    freq = np.fft.rfftfreq(n, d=1./FS)
    pw   = mag ** 2

    mag_ndc          = mag.copy(); mag_ndc[freq == 0] = 0.
    di               = int(np.argmax(mag_ndc))
    tot_mag          = mag.sum()
    centroid         = float((freq * mag).sum() / tot_mag) if tot_mag > 0 else 0.
    tot_pw           = pw.sum()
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
        f"{ch}_band0":         float(pw[(freq >= 0.)  & (freq < 0.5)].sum()),
        f"{ch}_band1":         float(pw[(freq >= 0.5) & (freq < 2.0)].sum()),
        f"{ch}_band2":         float(pw[(freq >= 2.0) & (freq < 5.0)].sum()),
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


# ── Per-window feature extraction (219-d total) ───────────────────────────

def extract_window(win, pres_ratio):
    """win: (n_frames, 7) — channels in CHANNELS order."""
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
        f[f"{ch}_skew"]     = float(scipy.stats.skew(x))       if len(x)>2 else 0.
        f[f"{ch}_kurt"]     = float(scipy.stats.kurtosis(x))   if len(x)>3 else 0.
        f[f"{ch}_range"]    = float(np.max(x) - np.min(x))
        f[f"{ch}_slope"]    = _slope(x)
        f[f"{ch}_diff_std"] = float(np.std(d))                 if len(d)>0 else 0.
        f[f"{ch}_diff_rms"] = float(np.sqrt(np.mean(d**2)))    if len(d)>0 else 0.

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
    mu                         = float(np.mean(spd))
    f["speed_impulsiveness"]   = f["speed_max_abs"] / mu if mu > 0 else 0.
    f["speed_active_frac"]     = float(np.mean(spd > SPEED_THRESH))

    zacc = np.abs(np.diff(np.diff(z)))
    f["z_accel_std"]           = float(np.std(zacc))  if len(zacc)>0 else 0.
    f["z_accel_max"]           = float(np.max(zacc))  if len(zacc)>0 else 0.

    spd_std = float(np.std(ch_data["speed"]))
    elev_r  = float(np.max(elev) - np.min(elev))
    f["elev_range_over_speed_std"] = elev_r / spd_std if spd_std > 0 else 0.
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


# ── Clip processing ───────────────────────────────────────────────────────

def process_clip(sig, state, pipeline):
    n_pres = int(np.sum(state == 1))
    if n_pres < MIN_PRES_FRAMES:
        return None
    pres_ratio = n_pres / len(state)

    if pipeline == "drop_absence":
        frames = preprocess_drop(sig, state)
    else:
        frames = preprocess_zerohold(sig, state)

    n = len(frames)
    if n < WINDOW_SIZE:
        windows = [frames]
    else:
        windows = [frames[s:s+WINDOW_SIZE]
                   for s in range(0, n - WINDOW_SIZE + 1, STRIDE)]

    win_feats = [extract_window(w, pres_ratio) for w in windows]
    return add_clip_agg(win_feats)


# ── Dataset loading from raw CSVs ─────────────────────────────────────────

def load_raw(pipeline):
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
                except Exception as e:
                    print(f"  [WARN] {csv_path}: {e}")
                    continue
                wfs = process_clip(sig, state, pipeline)
                if wfs is None:
                    continue
                for wf in wfs:
                    records.append({"subject": subj_dir.name,
                                    "action":  act_dir.name,
                                    "clip_id": clip_id,
                                    "features": wf})
                clip_id += 1
    return records


# ── LOSO evaluation ───────────────────────────────────────────────────────

def evaluate_rf(records):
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

    preds, trues = [], []
    for subj in sorted(set(subjects.tolist())):
        te = subjects == subj; tr = ~te
        sc  = StandardScaler()
        Xtr = np.nan_to_num(sc.fit_transform(X[tr]), nan=0., posinf=0., neginf=0.)
        Xte = np.nan_to_num(sc.transform(X[te]),     nan=0., posinf=0., neginf=0.)
        rf  = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=2,
                                     class_weight="balanced", random_state=42, n_jobs=-1)
        rf.fit(Xtr, y[tr])
        probs = rf.predict_proba(Xte)
        for cid in sorted(set(cids[te].tolist())):
            mask = cids[te] == cid
            preds.append(int(np.argmax(probs[mask].mean(axis=0))))
            trues.append(clip_true[int(cid)])

    return float(accuracy_score(trues, preds)), float(f1_score(trues, preds, average="macro"))


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    print("Lag handling (drop_absence pipeline):")
    print("  autocorr(x, L) returns NaN when len(x) <= L.")
    print("  NaN values are replaced with 0.0 by StandardScaler (Section V.C).")
    print("  Affected: lag-75 for windows <76 frames, etc.\n")

    rows = []
    for pl in ["drop_absence", "zero_hold"]:
        print(f"Pipeline '{pl}': loading ...", flush=True)
        recs   = load_raw(pl)
        n_clip = len(set(r["clip_id"] for r in recs))
        n_win  = len(recs)
        print(f"  {n_clip} clips, {n_win} windows — running LOSO ...", flush=True)
        acc, f1 = evaluate_rf(recs)
        print(f"  acc={acc*100:.2f}%  macro_f1={f1*100:.2f}%")
        rows.append({"pipeline": pl, "n_clips": n_clip,
                     "n_windows": n_win, "accuracy": acc, "macro_f1": f1})

    print("\n" + "=" * 65)
    for r in rows:
        print(f"  {r['pipeline']:<16}  clips={r['n_clips']}  "
              f"acc={r['accuracy']*100:.2f}%  f1={r['macro_f1']*100:.2f}%")
    print("=" * 65)

    if len(rows) == 2:
        gap = (rows[0]["accuracy"] - rows[1]["accuracy"]) * 100
        print(f"\nDrop-absence vs zero-hold gap: {gap:+.2f} pp")

    drop_acc = rows[0]["accuracy"] * 100
    if abs(drop_acc - 91.59) > 1.0:
        print(f"\nWARNING: drop_absence gives {drop_acc:.2f}%, expected ~91.59%.")
        print("Feature extraction may not match hc.load_dataset() exactly.")
        print("Do not report zero_hold result until drop_absence is verified.")
    else:
        print(f"\nVERIFICATION OK: drop_absence ({drop_acc:.2f}%) matches baseline.")

    df = pd.DataFrame(rows, columns=["pipeline","n_clips","n_windows","accuracy","macro_f1"])
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    df.to_csv(RESULT_PATH, index=False)
    print(f"\nCSV saved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()