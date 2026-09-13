#!/usr/bin/env python3
"""Review round C: (1) fixed-844 nested recompute, (2) 5-seed RF variance,
(3) presence-ratio ablation. Loads features once (threshold 20 superset)."""
from __future__ import annotations
import csv, os, sys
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]

hc.EXCLUDE_CLASSES = ["squat"]; hc.ACTIONS = [a for a in hc.ALL_ACTIONS if a != "squat"]
hc.MIN_PRES_FRAMES = 20  # superset


def load():
    recs, cid = [], 0
    for person in sorted(os.listdir(DATA_DIR)):
        pp = DATA_DIR / person
        if not pp.is_dir(): continue
        for action in hc.ACTIONS:
            ap = pp / action
            if not ap.is_dir(): continue
            for fn in sorted(os.listdir(ap)):
                if not fn.lower().endswith(".csv"): continue
                import pandas as pd
                df = pd.read_csv(ap / fn)
                npres = hc.n_presence(df)
                if npres < 20: continue
                pres = df[df["state"] == "presence"].reset_index(drop=True) if "state" in df else df
                pr = len(pres) / len(df)
                wf = [hc.extract_features(w, pr) for w in hc.get_windows(pres)]
                agg = {}
                for k in hc.CLIP_AGG_KEYS:
                    if k in wf[0]:
                        v = [f[k] for f in wf]; agg[f"clip_max_{k}"] = float(max(v)); agg[f"clip_mean_{k}"] = float(np.mean(v))
                for w in wf:
                    recs.append({"subject": person, "action": action, "clip_id": cid,
                                 "n_pres": npres, "features": {**w, **agg}})
                cid += 1
    return recs


def scale(a, b):
    sc = StandardScaler()
    return (np.nan_to_num(sc.fit_transform(a), nan=0., posinf=0., neginf=0.),
            np.nan_to_num(sc.transform(b), nan=0., posinf=0., neginf=0.))


def loso(X, y, subjects, clip_ids, ct, keep_mask, seed, feat_idx=None):
    """Pooled clip-vote LOSO over clips where keep_mask is True. Returns (acc, f1, y_true, y_pred)."""
    preds, trues = [], []
    for s in sorted(set(subjects[keep_mask].tolist())):
        te = keep_mask & (subjects == s); tr = keep_mask & (subjects != s)
        Xtr = X[tr][:, feat_idx] if feat_idx is not None else X[tr]
        Xte = X[te][:, feat_idx] if feat_idx is not None else X[te]
        Xtr, Xte = scale(Xtr, Xte)
        m = RandomForestClassifier(n_estimators=600, min_samples_leaf=2, class_weight="balanced",
                                   random_state=seed, n_jobs=-1).fit(Xtr, y[tr])
        pr = m.predict_proba(Xte); cte = clip_ids[te]
        for cid in np.unique(cte):
            mk = cte == cid
            preds.append(int(np.argmax(pr[mk].mean(axis=0)))); trues.append(ct[int(cid)])
    return accuracy_score(trues, preds), f1_score(trues, preds, average="macro"), trues, preds


def main():
    import sklearn; print("scikit-learn", sklearn.__version__, flush=True)
    recs = load()
    fk = sorted(recs[0]["features"].keys())
    X = np.array([[r["features"][k] for k in fk] for r in recs], dtype=np.float64)
    le = LabelEncoder(); y = le.fit_transform([r["action"] for r in recs])
    subjects = np.array([r["subject"] for r in recs]); npres = np.array([r["n_pres"] for r in recs])
    clip_ids = np.array([r["clip_id"] for r in recs])
    ct = {int(c): int(y[np.where(clip_ids == c)[0][0]]) for c in np.unique(clip_ids)}
    m40 = npres >= 40
    print(f"loaded: {len(recs)} windows; clips@40={len(set(clip_ids[m40].tolist()))}, "
          f"clips@20={len(set(clip_ids.tolist()))}", flush=True)

    # ---- (2) 5-seed variance (219 feat, thr40, 844 clips) ----
    print("\n=== (2) 5-seed RF variance (600 trees, 844 clips, 219 feat) ===", flush=True)
    accs, f1s = [], []
    base_seed42 = None
    for seed in [42, 1, 2, 3, 4]:
        a, f, _, _ = loso(X, y, subjects, clip_ids, ct, m40, seed)
        accs.append(a); f1s.append(f)
        if seed == 42: base_seed42 = (a, f)
        print(f"  seed={seed}: acc={a*100:.2f}%  macroF1={f*100:.2f}%", flush=True)
    print(f"  MEAN+-STD: acc={np.mean(accs)*100:.2f}+-{np.std(accs,ddof=1)*100:.2f}%  "
          f"macroF1={np.mean(f1s)*100:.2f}+-{np.std(f1s,ddof=1)*100:.2f}%", flush=True)

    # ---- (3) presence-ratio ablation (seed 42, thr40) ----
    print("\n=== (3) presence_ratio ablation (seed 42, 844 clips) ===", flush=True)
    pr_idx = fk.index("presence_ratio")
    keep_idx = [i for i in range(len(fk)) if i != pr_idx]
    a_full, f_full = base_seed42
    a_drop, f_drop, tr_d, pr_d = loso(X, y, subjects, clip_ids, ct, m40, 42, feat_idx=keep_idx)
    ss = le.transform(["stand_still"])[0]
    ss_recall_drop = recall_score([t for t in tr_d], [p for p in pr_d], labels=[ss], average="macro")
    # stand_still recall WITH presence_ratio (recompute preds for full to get ss recall)
    _, _, tr_f, pr_f = loso(X, y, subjects, clip_ids, ct, m40, 42)
    ss_recall_full = recall_score(tr_f, pr_f, labels=[ss], average="macro")
    print(f"  WITH presence_ratio (219): acc={a_full*100:.2f}%  macroF1={f_full*100:.2f}%  "
          f"stand_still recall={ss_recall_full*100:.1f}%", flush=True)
    print(f"  WITHOUT presence_ratio(218): acc={a_drop*100:.2f}%  macroF1={f_drop*100:.2f}%  "
          f"stand_still recall={ss_recall_drop*100:.1f}%", flush=True)
    print(f"  delta: acc={ (a_drop-a_full)*100:+.2f}pp  macroF1={(f_drop-f_full)*100:+.2f}pp  "
          f"ss_recall={(ss_recall_drop-ss_recall_full)*100:+.1f}pp", flush=True)

    # ---- (1) fixed-844 nested recompute (reuse selections) ----
    print("\n=== (1) nested recompute on fixed 844 set ===", flush=True)
    pmap = {r[0]: r[2] for r in [row for row in csv.reader(open(PRIVATE_MAP)) if row and not row[0].startswith('#')][1:]}
    sel = {pmap[r["subject"]]: (int(r["mls"] if "mls" in r else r["leaf"]), int(r["trees"]), int(r["threshold"]))
           for r in csv.DictReader(open(RESULTS_DIR/'t2_5_nested_selections_verify.csv'))}
    def nested_eval(test_mask_thr):
        preds, trues = [], []
        for s in sorted(set(subjects.tolist())):
            leaf, trees, thr = sel[s]
            tr = (subjects != s) & (npres >= thr)
            te = (subjects == s) & test_mask_thr(s)
            Xtr, Xte = scale(X[tr], X[te])
            m = RandomForestClassifier(n_estimators=trees, min_samples_leaf=leaf, class_weight="balanced",
                                       random_state=42, n_jobs=-1).fit(Xtr, y[tr])
            pr = m.predict_proba(Xte); cte = clip_ids[te]
            for cid in np.unique(cte):
                mk = cte == cid
                preds.append(int(np.argmax(pr[mk].mean(axis=0)))); trues.append(ct[int(cid)])
        return accuracy_score(trues, preds), f1_score(trues, preds, average="macro"), len(trues)
    # 846 version: test at each fold's selected threshold (reproduce original)
    a846, f846, n846 = nested_eval(lambda s: (subjects == s) & (npres >= sel[s][2]))
    # 844 version: test fixed at thr40
    a844, f844, n844 = nested_eval(lambda s: (subjects == s) & (npres >= 40))
    print(f"  nested @selected-thr (reproduce 846): acc={a846*100:.2f}%  macroF1={f846*100:.2f}%  n={n846}", flush=True)
    print(f"  nested on fixed 844 set:              acc={a844*100:.2f}%  macroF1={f844*100:.2f}%  n={n844}", flush=True)
    print(f"  flat baseline (seed42, 844):          acc={a_full*100:.2f}%  macroF1={f_full*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
