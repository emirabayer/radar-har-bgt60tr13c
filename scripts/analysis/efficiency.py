#!/usr/bin/env python3
"""
T2.9 — Laptop-based efficiency measurement.

Measures on the development machine (not on embedded / edge hardware):
  (a) Serialised model file size: raw pickle and joblib compressed.
  (b) Single-clip inference latency (model.predict_proba + scaler.transform),
      averaged over many repetitions.
  (c) Peak memory footprint during clip inference (tracemalloc).

All numbers reported explicitly as laptop-based; on-device / embedded-
hardware validation has not been performed and is future work.

Outputs results/t2_9_efficiency.csv
"""
from __future__ import annotations

import pickle, time, tracemalloc
from pathlib import Path

import os
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
DATA_DIR = Path(os.environ.get("RADAR_HAR_DATA", str(REPO_ROOT / "data" / "people")))
RESULTS_DIR = REPO_ROOT / "results"
PRIVATE_MAP = REPO_ROOT / "prev_code" / "SUBJECT_ID_MAP.PRIVATE.csv"
from radar_har import legacy as hc


import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler


TASK_DIR    = Path(__file__).resolve().parent
RESULT_PATH = RESULTS_DIR / "t2_9_efficiency.csv"
MODEL_PATH  = RESULTS_DIR / "t2_9_rf_model.joblib"

N_TREES          = 600
N_REPS_WINDOW    = 1000   # repetitions for per-window latency
N_REPS_CLIP      = 500    # repetitions for per-clip latency
# Approximate number of windows per clip at default settings
# (100-frame window, 25-frame stride, ~250 presence frames → 7 windows)
WINDOWS_PER_CLIP = 7


def main():
    # ── load dataset and fit RF on everything ──────────────────────────
    print("Loading dataset via hc.load_dataset() ...")
    records   = hc.load_dataset(str(DATA_DIR))
    feat_keys = sorted(records[0]["features"].keys())
    X_raw = np.array([[r["features"][k] for k in feat_keys] for r in records],
                     dtype=np.float64)
    le = LabelEncoder()
    y  = le.fit_transform([r["action"] for r in records])
    print(f"  {len(records)} windows, {len(feat_keys)} features, "
          f"{len(le.classes_)} classes")

    print("\nFitting RF on full dataset (n_estimators=600) ...")
    scaler = StandardScaler()
    X_sc   = np.nan_to_num(scaler.fit_transform(X_raw),
                           nan=0., posinf=0., neginf=0.)
    t0 = time.perf_counter()
    model = RandomForestClassifier(
        n_estimators=N_TREES, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    model.fit(X_sc, y)
    print(f"  Fit time: {time.perf_counter()-t0:.1f}s")

    RESULTS_DIR.mkdir(exist_ok=True, parents=True)

    # ── (a) model file size ────────────────────────────────────────────
    bundle = {"model": model, "scaler": scaler,
              "feat_keys": feat_keys, "label_encoder": le}

    pkl_path = RESULTS_DIR / "t2_9_rf_model.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f)
    size_pkl_mb = pkl_path.stat().st_size / (1024 ** 2)
    pkl_path.unlink()   # remove after measuring; keep only joblib version

    joblib.dump(bundle, MODEL_PATH, compress=3)
    size_jbl_mb = MODEL_PATH.stat().st_size / (1024 ** 2)

    print(f"\n(a) Model file size:")
    print(f"    Uncompressed pickle:    {size_pkl_mb:.1f} MB")
    print(f"    joblib compress=3:      {size_jbl_mb:.1f} MB")

    # ── (b) inference latency ──────────────────────────────────────────
    # Use first window's raw features so scaler.transform is included
    single_raw = X_raw[0:1].copy()   # (1, 219), raw unscaled

    # per-window latency (scaler.transform + predict_proba)
    for _ in range(20):               # warm-up
        xsc = np.nan_to_num(scaler.transform(single_raw),
                            nan=0., posinf=0., neginf=0.)
        model.predict_proba(xsc)

    win_lats = []
    for _ in range(N_REPS_WINDOW):
        t0 = time.perf_counter()
        xsc = np.nan_to_num(scaler.transform(single_raw),
                            nan=0., posinf=0., neginf=0.)
        model.predict_proba(xsc)
        win_lats.append((time.perf_counter() - t0) * 1000)

    win_mean_ms   = float(np.mean(win_lats))
    win_median_ms = float(np.median(win_lats))
    win_p95_ms    = float(np.percentile(win_lats, 95))

    # per-clip latency (WINDOWS_PER_CLIP windows → vote)
    clip_raw = np.tile(single_raw, (WINDOWS_PER_CLIP, 1))   # (7, 219)

    clip_lats = []
    for _ in range(N_REPS_CLIP):
        t0 = time.perf_counter()
        xsc   = np.nan_to_num(scaler.transform(clip_raw),
                              nan=0., posinf=0., neginf=0.)
        probs = model.predict_proba(xsc)
        _     = int(np.argmax(probs.mean(axis=0)))
        clip_lats.append((time.perf_counter() - t0) * 1000)

    clip_mean_ms   = float(np.mean(clip_lats))
    clip_median_ms = float(np.median(clip_lats))

    print(f"\n(b) Inference latency (scaler.transform + predict_proba):")
    print(f"    Per-window ({N_REPS_WINDOW} reps):")
    print(f"      mean={win_mean_ms:.3f} ms  "
          f"median={win_median_ms:.3f} ms  p95={win_p95_ms:.3f} ms")
    print(f"    Per-clip (~{WINDOWS_PER_CLIP} windows, {N_REPS_CLIP} reps):")
    print(f"      mean={clip_mean_ms:.3f} ms  median={clip_median_ms:.3f} ms")
    print(f"    (Feature extraction from raw CSV not included in this timing.)")

    # ── (c) peak memory during clip inference ──────────────────────────
    tracemalloc.start()
    xsc   = np.nan_to_num(scaler.transform(clip_raw), nan=0., posinf=0., neginf=0.)
    probs = model.predict_proba(xsc)
    _     = int(np.argmax(probs.mean(axis=0)))
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024 ** 2)

    print(f"\n(c) Peak memory (single-clip inference): {peak_mb:.2f} MB")

    # ── save ───────────────────────────────────────────────────────────
    rows = [
        {"metric": "model_size_pkl_mb",        "value": round(size_pkl_mb, 1),
         "unit": "MB",  "note": "uncompressed pickle (RF+scaler+encoder)"},
        {"metric": "model_size_joblib_mb",      "value": round(size_jbl_mb, 1),
         "unit": "MB",  "note": "joblib compress=3 (deployment artifact)"},
        {"metric": "latency_per_window_mean_ms","value": round(win_mean_ms, 3),
         "unit": "ms",  "note": f"scaler+predict, {N_REPS_WINDOW} reps"},
        {"metric": "latency_per_window_med_ms", "value": round(win_median_ms, 3),
         "unit": "ms",  "note": f"scaler+predict, {N_REPS_WINDOW} reps"},
        {"metric": "latency_per_window_p95_ms", "value": round(win_p95_ms, 3),
         "unit": "ms",  "note": f"scaler+predict, {N_REPS_WINDOW} reps"},
        {"metric": "latency_per_clip_mean_ms",  "value": round(clip_mean_ms, 3),
         "unit": "ms",  "note": f"~{WINDOWS_PER_CLIP} windows+vote, {N_REPS_CLIP} reps"},
        {"metric": "latency_per_clip_med_ms",   "value": round(clip_median_ms, 3),
         "unit": "ms",  "note": f"~{WINDOWS_PER_CLIP} windows+vote, {N_REPS_CLIP} reps"},
        {"metric": "peak_memory_inference_mb",  "value": round(peak_mb, 2),
         "unit": "MB",  "note": "single-clip, tracemalloc"},
    ]

    df = pd.DataFrame(rows, columns=["metric", "value", "unit", "note"])
    df.to_csv(RESULT_PATH, index=False)

    print("\nEfficiency summary (laptop-based; no embedded-hardware validation):")
    print("=" * 68)
    for _, r in df.iterrows():
        print(f"  {r.metric:<38s}  {str(r.value):>8}  {r.unit}")
    print("=" * 68)
    print(f"\nJoblib model saved to: {MODEL_PATH}")
    print(f"CSV saved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()