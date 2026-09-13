#!/usr/bin/env python3
"""
Significance tests across the 17 LOSO folds.
(a) RF vs full 4-model soft-voting ensemble (Section VII-D)
(b) full-219 vs 219-minus-clip_aggregate  (Table IX)
(c) full-219 vs 219-minus-spectral        (Table IX)

Paired Wilcoxon signed-rank on per-fold clip accuracy + paired bootstrap CI
on the mean per-fold difference. Per-fold RF-full and the ensemble come from
the SAME fold fits so they are exactly paired.
"""
from __future__ import annotations
import sys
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
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]

CH = ["azimuth", "distance", "elevation", "speed", "x", "y", "z"]
SPEC_SFX = ["dom_freq", "dom_mag", "spec_centroid", "spec_entropy", "band0", "band1", "band2"]
SPECTRAL = set(f"{c}_{s}" for c in CH for s in SPEC_SFX)                      # 49
CLIP_BASES = ["speed_max_abs", "speed_std", "speed_impulsiveness", "speed_active_frac",
              "z_range", "z_diff_rms", "elevation_diff_rms", "distance_range",
              "z_dom_freq", "speed_q90"]
CLIPAGG = set([f"clip_max_{b}" for b in CLIP_BASES] + [f"clip_mean_{b}" for b in CLIP_BASES])  # 20


def scale(a, b):
    sc = StandardScaler()
    return (np.nan_to_num(sc.fit_transform(a), nan=0., posinf=0., neginf=0.),
            np.nan_to_num(sc.transform(b),      nan=0., posinf=0., neginf=0.))


def clip_acc(probs, clip_ids_te, clip_true):
    ok = tot = 0
    for cid in np.unique(clip_ids_te):
        m = clip_ids_te == cid
        pred = int(np.argmax(probs[m].mean(axis=0)))
        ok += int(pred == clip_true[int(cid)]); tot += 1
    return ok / tot


def main():
    records = hc.load_dataset(str(DATA_DIR))
    fk = sorted(records[0]["features"].keys())
    X = np.array([[r["features"][k] for k in fk] for r in records], dtype=np.float64)
    le = LabelEncoder()
    y = le.fit_transform([r["action"] for r in records])
    subjects = np.array([r["subject"] for r in records])
    clip_ids = np.array([r["clip_id"] for r in records])
    clip_true = {}
    for cid in np.unique(clip_ids):
        clip_true[int(cid)] = int(y[np.where(clip_ids == cid)[0][0]])

    idx_full = list(range(len(fk)))
    idx_mspec = [i for i, k in enumerate(fk) if k not in SPECTRAL]
    idx_mclip = [i for i, k in enumerate(fk) if k not in CLIPAGG]
    print(f"features: full={len(idx_full)}  minus_spectral={len(idx_mspec)}  minus_clipagg={len(idx_mclip)}")
    print(f"(spectral removed={len(fk)-len(idx_mspec)}, clipagg removed={len(fk)-len(idx_mclip)})")

    subs = sorted(set(subjects.tolist()))
    per = {k: [] for k in ["rf_full", "ens_full", "rf_mspec", "rf_mclip"]}

    def new_rf():
        return RandomForestClassifier(n_estimators=600, min_samples_leaf=2,
                                      class_weight="balanced", random_state=42, n_jobs=-1)

    for i, s in enumerate(subs):
        te = subjects == s; tr = ~te
        cte = clip_ids[te]
        # full-feature fold: 4 ensemble models (rf comes from here)
        Xtr, Xte = scale(X[tr][:, idx_full], X[te][:, idx_full])
        models = hc.make_models()
        probs = {}
        for name, m in models.items():
            m.fit(Xtr, y[tr]); probs[name] = m.predict_proba(Xte)
        ens = np.mean([probs[k] for k in ["lgbm", "xgb", "rf", "et"]], axis=0)
        per["rf_full"].append(clip_acc(probs["rf"], cte, clip_true))
        per["ens_full"].append(clip_acc(ens, cte, clip_true))
        # minus-spectral RF
        Xtr2, Xte2 = scale(X[tr][:, idx_mspec], X[te][:, idx_mspec])
        rf = new_rf(); rf.fit(Xtr2, y[tr])
        per["rf_mspec"].append(clip_acc(rf.predict_proba(Xte2), cte, clip_true))
        # minus-clipagg RF
        Xtr3, Xte3 = scale(X[tr][:, idx_mclip], X[te][:, idx_mclip])
        rf = new_rf(); rf.fit(Xtr3, y[tr])
        per["rf_mclip"].append(clip_acc(rf.predict_proba(Xte3), cte, clip_true))
        print(f"  fold {i+1:2d} {s[:12]:<12}  rf={per['rf_full'][-1]*100:5.1f}  "
              f"ens={per['ens_full'][-1]*100:5.1f}  -spec={per['rf_mspec'][-1]*100:5.1f}  "
              f"-clip={per['rf_mclip'][-1]*100:5.1f}", flush=True)

    for k in per:
        per[k] = np.array(per[k])
    print("\npooled-equivalent per-fold means:")
    for k in per:
        print(f"  {k:10s} mean={per[k].mean()*100:.2f}%  std={per[k].std(ddof=1)*100:.2f}%")

    def report(name, a, b):
        d = a - b
        print(f"\n=== {name} ===")
        print(f"  per-fold diff (a-b): mean={d.mean()*100:+.3f}pp  nonzero={int((d!=0).sum())}/17")
        print(f"  diffs*100: {np.round(d*100,2).tolist()}")
        try:
            w = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            print(f"  Wilcoxon signed-rank: W={w.statistic:.1f}  p={w.pvalue:.4f}")
        except Exception as e:
            print(f"  Wilcoxon: {e}")
        # paired bootstrap CI on mean diff
        rng = np.random.default_rng(42)
        boots = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(20000)])
        lo, hi = np.percentile(boots, [2.5, 97.5]) * 100
        print(f"  bootstrap 95% CI of mean diff: [{lo:+.3f}, {hi:+.3f}] pp")

    report("(a) RF vs full 4-model ensemble", per["rf_full"], per["ens_full"])
    report("(b) full-219 vs minus-clip_aggregate", per["rf_full"], per["rf_mclip"])
    report("(c) full-219 vs minus-spectral", per["rf_full"], per["rf_mspec"])


if __name__ == "__main__":
    main()
