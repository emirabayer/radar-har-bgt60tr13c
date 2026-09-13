#!/usr/bin/env python3
"""Paired Wilcoxon + bootstrap CI for ALL SIX feature-group removals vs full-219
(RF, per-fold clip accuracy). Completes the VII-C significance picture."""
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
STAT = ["mean","std","min","max","median","rms","iqr","skew","kurt","range","slope","diff_std","diff_rms"]
TEMP = ["zcr","ac10","ac25","ac50","ac75"]
SPEC = ["dom_freq","dom_mag","spec_centroid","spec_entropy","band0","band1","band2"]
PEAK = ["n_peaks","mean_pk_h"]
ACTV = ["speed_max_abs","speed_q90","speed_impulsiveness","speed_active_frac","z_accel_std",
        "z_accel_max","elev_range_over_speed_std","corr_speed_elev","corr_speed_dist","presence_ratio"]
CLIP_BASES = ["speed_max_abs","speed_std","speed_impulsiveness","speed_active_frac","z_range",
              "z_diff_rms","elevation_diff_rms","distance_range","z_dom_freq","speed_q90"]
GROUPS = {
    "statistical":       set(f"{c}_{s}" for c in CH for s in STAT),
    "temporal":          set(f"{c}_{s}" for c in CH for s in TEMP),
    "spectral":          set(f"{c}_{s}" for c in CH for s in SPEC),
    "peak":              set(f"{c}_{s}" for c in CH for s in PEAK),
    "activity_specific": set(ACTV),
    "clip_aggregate":    set([f"clip_max_{b}" for b in CLIP_BASES] + [f"clip_mean_{b}" for b in CLIP_BASES]),
}


def scale(a, b):
    sc = StandardScaler()
    return (np.nan_to_num(sc.fit_transform(a), nan=0., posinf=0., neginf=0.),
            np.nan_to_num(sc.transform(b), nan=0., posinf=0., neginf=0.))


def clip_acc(probs, cte, ct):
    ok = tot = 0
    for cid in np.unique(cte):
        m = cte == cid
        ok += int(int(np.argmax(probs[m].mean(axis=0))) == ct[int(cid)]); tot += 1
    return ok / tot


def main():
    records = hc.load_dataset(str(DATA_DIR))
    fk = sorted(records[0]["features"].keys())
    X = np.array([[r["features"][k] for k in fk] for r in records], dtype=np.float64)
    y = LabelEncoder().fit_transform([r["action"] for r in records])
    subjects = np.array([r["subject"] for r in records])
    clip_ids = np.array([r["clip_id"] for r in records])
    ct = {int(c): int(y[np.where(clip_ids == c)[0][0]]) for c in np.unique(clip_ids)}
    for g in GROUPS:
        assert len(GROUPS[g] & set(fk)) == len(GROUPS[g]), (g, GROUPS[g] - set(fk))

    idx = {"full": list(range(len(fk)))}
    for g in GROUPS:
        idx[g] = [i for i, k in enumerate(fk) if k not in GROUPS[g]]

    subs = sorted(set(subjects.tolist()))
    per = {k: [] for k in idx}
    def rf(): return RandomForestClassifier(n_estimators=600, min_samples_leaf=2,
                                            class_weight="balanced", random_state=42, n_jobs=-1)
    for i, s in enumerate(subs):
        te = subjects == s; tr = ~te; cte = clip_ids[te]
        for key, cols in idx.items():
            Xtr, Xte = scale(X[tr][:, cols], X[te][:, cols])
            m = rf(); m.fit(Xtr, y[tr])
            per[key].append(clip_acc(m.predict_proba(Xte), cte, ct))
        print(f"  fold {i+1:2d}/17 done", flush=True)
    for k in per: per[k] = np.array(per[k])

    full = per["full"]
    print(f"\nfull-219 per-fold mean = {full.mean()*100:.2f}%")
    print(f"{'group removed':<18}{'meanΔpp':>9}{'Wilcoxon p':>12}{'boot95CI(pp)':>22}{'nz/17':>7}")
    rng = np.random.default_rng(42)
    for g in GROUPS:
        d = full - per[g]                       # positive = removing hurts
        try:
            p = stats.wilcoxon(full, per[g], zero_method="wilcox").pvalue
        except Exception:
            p = float("nan")
        boots = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(20000)]) * 100
        lo, hi = np.percentile(boots, [2.5, 97.5])
        sig = "*" if p < 0.05 else " "
        print(f"{g:<18}{d.mean()*100:>+8.2f} {p:>11.4f}{sig}  [{lo:>+6.2f},{hi:>+6.2f}]{int((d!=0).sum()):>6d}")


if __name__ == "__main__":
    main()
