#!/usr/bin/env python3
"""
T2.5 — Nested LOSO with THREE jointly-nested hyperparameters.

The headline 91.59% flat LOSO fixes min_samples_leaf=2, 600 trees, and a
40-frame presence threshold. The external review noted that all three were
selected against the same outer 17-fold LOSO score. This script nests all
three: for each of the 17 outer folds, an inner 5-fold CV over the remaining
16 subjects jointly selects
    min_samples_leaf  in {1, 2, 5}
    n_estimators      in {150, 300, 600}
    presence thresh.  in {20, 30, 40, 50}
scored by inner window-level accuracy (same inner metric as the original
leaf-only protocol). The selected config is refit on the outer-train subjects
and evaluated by clip-level vote on the held-out subject.

Efficiency (results identical to the naive grid, verified at startup):
  * Feature extraction is threshold-INDEPENDENT: the presence threshold only
    controls which clips are included (quality filter), not any clip's feature
    values. We extract once at the most inclusive threshold (20) and filter by
    each clip's presence-frame count. Verified: clip counts per threshold match
    the published sweep (20->846, 30->844, 40->844, 50->843).
  * n_estimators is nested via warm_start (grow 150->300->600), giving the same
    trees as three independent fits. Asserted equal at startup.
  * Thresholds that yield an identical clip mask (30 and 40) are computed once.

Because n_estimators is itself nested here, the inner CV uses the real candidate
tree counts (unlike the original leaf-only protocol, which used a fixed reduced
200 trees for inner speed). The selected threshold filters both outer-train and
outer-test clips, so the nested test set can differ from the flat 844 by the few
clips whose inclusion depends on the threshold; the pooled nested clip count is
reported alongside the accuracy.
"""
from __future__ import annotations

import csv
import os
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
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

TASK_DIR    = Path(__file__).resolve().parent
ROOT_DIR    = TASK_DIR.parent
RESULT_PATH = RESULTS_DIR / os.environ.get("T2_5_RESULT", "t2_5_nested_loso.csv")
SELECT_PATH = RESULTS_DIR / os.environ.get("T2_5_SELECT", "t2_5_nested_selections.csv")
PMAP_PATH   = PRIVATE_MAP


LEAF_CANDIDATES   = [1, 2, 5]
TREE_CANDIDATES   = [150, 300, 600]     # nested via warm_start
THRESH_CANDIDATES = [20, 30, 40, 50]
HEADLINE_THRESH   = 40                  # flat headline uses this
HEADLINE_LEAF     = 2
HEADLINE_TREES    = 600
N_INNER           = 5
SEED              = 42
LOAD_THRESHOLD    = 20                  # most inclusive; features are threshold-independent


def load_pmap():
    rows = [r for r in csv.reader(open(PMAP_PATH)) if r and not r[0].startswith("#")]
    return {r[2]: r[0] for r in rows[1:]}   # original_folder -> P-id


def load_with_npres(data_dir):
    """hc.load_dataset clone that also records each clip's presence-frame count."""
    recs, cid = [], 0
    for person in sorted(os.listdir(data_dir)):
        pp = os.path.join(data_dir, person)
        if not os.path.isdir(pp):
            continue
        for action in hc.ACTIONS:
            ap = os.path.join(pp, action)
            if not os.path.isdir(ap):
                continue
            for fn in sorted(os.listdir(ap)):
                if not fn.lower().endswith(".csv"):
                    continue
                df = pd.read_csv(os.path.join(ap, fn))
                npres = hc.n_presence(df)
                if npres < LOAD_THRESHOLD:
                    continue
                pres = (df[df["state"] == "presence"].reset_index(drop=True)
                        if "state" in df.columns else df.reset_index(drop=True))
                pr = len(pres) / len(df)
                wf = [hc.extract_features(w, pr) for w in hc.get_windows(pres)]
                agg = {}
                for k in hc.CLIP_AGG_KEYS:
                    if k in wf[0]:
                        v = [f[k] for f in wf]
                        agg[f"clip_max_{k}"] = float(max(v))
                        agg[f"clip_mean_{k}"] = float(np.mean(v))
                for w in wf:
                    recs.append({"subject": person, "action": action, "clip_id": cid,
                                 "n_pres": npres, "features": {**w, **agg}})
                cid += 1
    return recs


def scale(Xtr, Xte):
    sc = StandardScaler()
    a = np.nan_to_num(sc.fit_transform(Xtr), nan=0., posinf=0., neginf=0.)
    b = np.nan_to_num(sc.transform(Xte),      nan=0., posinf=0., neginf=0.)
    return a, b


def clip_vote(probs, clip_ids_test, clip_true):
    preds, trues = [], []
    for cid in sorted(set(clip_ids_test.tolist())):
        m = clip_ids_test == cid
        preds.append(int(np.argmax(probs[m].mean(axis=0))))
        trues.append(clip_true[int(cid)])
    return preds, trues


def rf(n_estimators, leaf, warm_start=False):
    return RandomForestClassifier(
        n_estimators=n_estimators, min_samples_leaf=leaf,
        class_weight="balanced", random_state=SEED, n_jobs=-1,
        warm_start=warm_start)


def verify_warmstart(X, y):
    """Assert warm_start growth 150->300->600 == three independent direct fits."""
    ntr = min(1500, len(X) - 200)
    Xtr, ytr, Xte = X[:ntr], y[:ntr], X[ntr:ntr + 200]
    Xs, Xt = scale(Xtr, Xte)
    warm = rf(150, 2, warm_start=True)
    warm.fit(Xs, ytr); p150w = warm.predict_proba(Xt)
    warm.n_estimators = 300; warm.fit(Xs, ytr); p300w = warm.predict_proba(Xt)
    warm.n_estimators = 600; warm.fit(Xs, ytr); p600w = warm.predict_proba(Xt)
    for n, pw in [(150, p150w), (300, p300w), (600, p600w)]:
        pd_ = rf(n, 2).fit(Xs, ytr).predict_proba(Xt)
        assert np.allclose(pw, pd_, atol=1e-12), f"warm_start != direct at {n} trees"
    print("  warm_start growth verified identical to direct fits (150/300/600).")


def main():
    hc.EXCLUDE_CLASSES = ["squat"]
    hc.ACTIONS = [a for a in hc.ALL_ACTIONS if a not in hc.EXCLUDE_CLASSES]
    pmap = load_pmap()

    print(f"Loading dataset at threshold={LOAD_THRESHOLD} (features are threshold-independent) ...",
          flush=True)
    recs = load_with_npres(str(DATA_DIR))
    feat_keys = sorted(recs[0]["features"].keys())
    X = np.array([[r["features"][k] for k in feat_keys] for r in recs], dtype=np.float64)
    le = LabelEncoder()
    y = le.fit_transform([r["action"] for r in recs])
    subjects = np.array([r["subject"] for r in recs])
    npres    = np.array([r["n_pres"]  for r in recs])
    clip_ids = np.array([r["clip_id"] for r in recs])
    clip_true = {}
    for cid in sorted(set(clip_ids.tolist())):
        i = np.where(clip_ids == cid)[0][0]
        clip_true[int(cid)] = int(y[i])
    subs = sorted(set(subjects.tolist()))
    print(f"  {len(recs)} windows, {len(set(clip_ids.tolist()))} clips, "
          f"{len(subs)} subjects, {len(feat_keys)} features")
    for t in THRESH_CANDIDATES:
        m = npres >= t
        print(f"  threshold {t}: {len(set(clip_ids[m].tolist()))} clips, {int(m.sum())} windows")

    print("Verifying warm_start exactness ...", flush=True)
    verify_warmstart(X, y)

    # ── (A) Flat LOSO at the headline config ──────────────────────────────
    print(f"\n(A) Flat LOSO  [leaf={HEADLINE_LEAF}, {HEADLINE_TREES} trees, "
          f"threshold={HEADLINE_THRESH}] ...", flush=True)
    base = npres >= HEADLINE_THRESH
    preds_a, trues_a = [], []
    for subj in subs:
        te = base & (subjects == subj)
        tr = base & (subjects != subj)
        Xtr, Xte = scale(X[tr], X[te])
        model = rf(HEADLINE_TREES, HEADLINE_LEAF).fit(Xtr, y[tr])
        p, t = clip_vote(model.predict_proba(Xte), clip_ids[te], clip_true)
        preds_a += p; trues_a += t
    acc_a = accuracy_score(trues_a, preds_a)
    f1_a  = f1_score(trues_a, preds_a, average="macro")
    print(f"    acc={acc_a*100:.2f}%  macro_f1={f1_a*100:.2f}%  ({len(trues_a)} clips)")

    # ── (B) Nested LOSO — joint (leaf, trees, threshold) ──────────────────
    print(f"\n(B) Nested LOSO  [inner {N_INNER}-fold jointly selects "
          f"leaf∈{LEAF_CANDIDATES}, trees∈{TREE_CANDIDATES}, "
          f"threshold∈{THRESH_CANDIDATES}] ...", flush=True)

    preds_b, trues_b = [], []
    selections = []
    for oi, subj in enumerate(subs):
        out_te = subjects == subj
        out_tr = subjects != subj
        tr_subs = sorted(set(subjects[out_tr].tolist()))
        rng = np.random.default_rng(SEED)
        shuffled = rng.permutation(tr_subs).tolist()
        folds = [shuffled[i::N_INNER] for i in range(N_INNER)]

        # distinct threshold masks (dedup identical ones, e.g. 30==40)
        thr_groups = {}   # frozenset(global clip ids at thr) -> representative thr list
        thr_mask = {}
        for thr in THRESH_CANDIDATES:
            thr_mask[thr] = npres >= thr
        seen = {}
        rep_of = {}
        for thr in THRESH_CANDIDATES:
            key = tuple(np.flatnonzero(thr_mask[thr]).tolist())
            if key in seen:
                rep_of[thr] = seen[key]
            else:
                seen[key] = thr; rep_of[thr] = thr

        # accumulate window correct/total per (leaf, trees, thr_rep)
        acc_num = {}; acc_den = {}
        for thr in THRESH_CANDIDATES:
            if rep_of[thr] != thr:
                continue  # computed under its representative
            tmask = thr_mask[thr]
            for fold in folds:
                fset = set(fold)
                itr = out_tr & tmask & np.array([s not in fset for s in subjects])
                ite = out_tr & tmask & np.array([s in fset for s in subjects])
                if ite.sum() == 0 or itr.sum() == 0:
                    continue
                Xtr, Xte = scale(X[itr], X[ite])
                yte = y[ite]
                for leaf in LEAF_CANDIDATES:
                    w = rf(TREE_CANDIDATES[0], leaf, warm_start=True)
                    for ti, nt in enumerate(TREE_CANDIDATES):
                        if ti > 0:
                            w.n_estimators = nt
                        w.fit(Xtr, y[itr])
                        pred = w.predict(Xte)
                        k = (leaf, nt, thr)
                        acc_num[k] = acc_num.get(k, 0) + int((pred == yte).sum())
                        acc_den[k] = acc_den.get(k, 0) + len(yte)

        # resolve scores for all thresholds (dedup copies share rep's score)
        best_key, best_score = None, -1.0
        for thr in THRESH_CANDIDATES:
            r = rep_of[thr]
            for leaf in LEAF_CANDIDATES:
                for nt in TREE_CANDIDATES:
                    num = acc_num[(leaf, nt, r)]; den = acc_den[(leaf, nt, r)]
                    s = num / den
                    if s > best_score:
                        best_score, best_key = s, (leaf, nt, thr)
        b_leaf, b_trees, b_thr = best_key

        # refit selected config on outer-train, eval on outer-test (both at b_thr)
        tmask = npres >= b_thr
        te = out_te & tmask
        tr = out_tr & tmask
        Xtr, Xte = scale(X[tr], X[te])
        model = rf(b_trees, b_leaf).fit(Xtr, y[tr])
        p, t = clip_vote(model.predict_proba(Xte), clip_ids[te], clip_true)
        preds_b += p; trues_b += t
        pid = pmap.get(subj, subj)
        selections.append({"subject": pid, "leaf": b_leaf, "trees": b_trees,
                           "threshold": b_thr, "inner_acc": round(best_score, 4)})
        print(f"  Fold {oi+1:2d}/17  {pid}  -> leaf={b_leaf} trees={b_trees} "
              f"thr={b_thr}  (inner={best_score*100:.1f}%)", flush=True)

    acc_b = accuracy_score(trues_b, preds_b)
    f1_b  = f1_score(trues_b, preds_b, average="macro")
    print(f"    acc={acc_b*100:.2f}%  macro_f1={f1_b*100:.2f}%  ({len(trues_b)} clips)")

    gap = (acc_a - acc_b) * 100
    print(f"\nGap (flat − nested): {gap:+.2f} pp")

    # ── save ──────────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(
        [{"protocol": "flat_loso",         "accuracy": acc_a, "macro_f1": f1_a,
          "n_clips": len(trues_a)},
         {"protocol": "nested_loso_joint", "accuracy": acc_b, "macro_f1": f1_b,
          "n_clips": len(trues_b)}],
        columns=["protocol", "accuracy", "macro_f1", "n_clips"]
    ).to_csv(RESULT_PATH, index=False)
    pd.DataFrame(selections,
                 columns=["subject", "leaf", "trees", "threshold", "inner_acc"]
                 ).to_csv(SELECT_PATH, index=False)
    print(f"\nCSV saved to: {RESULT_PATH}")
    print(f"Per-fold selections (P-numbers): {SELECT_PATH}")

    from collections import Counter
    print("\nSelected-config frequency across 17 folds:")
    print("  leaf :", dict(Counter(s['leaf'] for s in selections)))
    print("  trees:", dict(Counter(s['trees'] for s in selections)))
    print("  thr  :", dict(Counter(s['threshold'] for s in selections)))


if __name__ == "__main__":
    main()
