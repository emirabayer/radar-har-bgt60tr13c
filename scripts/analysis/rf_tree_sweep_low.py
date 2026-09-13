#!/usr/bin/env python3
"""
T2.1b — Fine-grained low-range tree-count sweep.

Complements Table X (t2_1_rf_tree_sweep.py, 25..800): shows the rise from
near-random to the plateau at very low tree counts. Same LOSO protocol,
same RF config (min_samples_leaf=2, class_weight='balanced', random_state=42).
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
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]

RESULT_PATH = RESULTS_DIR / "t2_1_low_tree_sweep.csv"

TREE_COUNTS = [1, 2, 3, 5, 7, 10, 15, 20, 25]


def evaluate_rf(tree_count: int, records: list):
    feat_keys = sorted(records[0]["features"].keys())
    X = np.array([[r["features"][k] for k in feat_keys] for r in records], dtype=np.float64)
    le = LabelEncoder()
    y = le.fit_transform([r["action"] for r in records])
    subjects = np.array([r["subject"] for r in records])
    clip_ids = np.array([r["clip_id"] for r in records])
    clip_true = {}
    for cid in sorted(set(clip_ids.tolist())):
        idx = np.where(clip_ids == cid)[0][0]
        clip_true[int(cid)] = int(le.transform([records[idx]["action"]])[0])

    preds, trues = [], []
    for subj in sorted(set(subjects.tolist())):
        te = subjects == subj
        tr = ~te
        sc = StandardScaler()
        Xtr = np.nan_to_num(sc.fit_transform(X[tr]), nan=0., posinf=0., neginf=0.)
        Xte = np.nan_to_num(sc.transform(X[te]),      nan=0., posinf=0., neginf=0.)
        model = RandomForestClassifier(n_estimators=tree_count, min_samples_leaf=2,
                                       class_weight="balanced", random_state=42, n_jobs=-1)
        model.fit(Xtr, y[tr])
        probs = model.predict_proba(Xte)
        for cid in sorted(set(clip_ids[te].tolist())):
            m = clip_ids[te] == cid
            preds.append(int(np.argmax(probs[m].mean(axis=0))))
            trues.append(clip_true[int(cid)])
    return float(accuracy_score(trues, preds)), float(f1_score(trues, preds, average="macro"))


def main():
    records = hc.load_dataset(str(DATA_DIR))
    if not records:
        raise RuntimeError(f"No records found under {DATA_DIR}")
    rows = []
    for n in TREE_COUNTS:
        acc, f1 = evaluate_rf(n, records)
        rows.append({"tree_count": n, "accuracy": acc, "macro_f1": f1})
        print(f"  trees={n:>3d}: acc={acc*100:.2f}%  macro_f1={f1*100:.2f}%", flush=True)
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows, columns=["tree_count", "accuracy", "macro_f1"]).to_csv(RESULT_PATH, index=False)
    print(f"\nCSV saved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()
