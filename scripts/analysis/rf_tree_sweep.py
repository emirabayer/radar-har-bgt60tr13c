#!/usr/bin/env python3
from __future__ import annotations

import os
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



TASK_DIR = Path(__file__).resolve().parent
RESULT_PATH = RESULTS_DIR / "t2_1_rf_tree_sweep.csv"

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
        test_mask = subjects == subj
        train_mask = ~test_mask

        X_train = X[train_mask].copy()
        X_test = X[test_mask].copy()
        y_train = y[train_mask]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

        model = RandomForestClassifier(
            n_estimators=tree_count,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)

        for cid in sorted(set(clip_ids[test_mask].tolist())):
            mask = clip_ids[test_mask] == cid
            pred = int(np.argmax(probs[mask].mean(axis=0)))
            preds.append(pred)
            trues.append(clip_true[int(cid)])

    acc = accuracy_score(trues, preds)
    f1 = f1_score(trues, preds, average="macro")
    return float(acc), float(f1)


def main():
    records = hc.load_dataset(str(DATA_DIR))
    if not records:
        raise RuntimeError(f"No records found under {DATA_DIR}")

    rows = []
    for n in range(25, 801, 25):
        acc, f1 = evaluate_rf(n, records)
        rows.append({"tree_count": n, "accuracy": acc, "macro_f1": f1})

    df = pd.DataFrame(rows, columns=["tree_count", "accuracy", "macro_f1"])
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    df.to_csv(RESULT_PATH, index=False)

    print("\nRandom Forest tree-count sweep (LOSO)")
    print("=" * 60)
    print(f"{'tree_count':>10}  {'accuracy':>10}  {'macro_f1':>10}")
    print("-" * 60)
    for r in rows:
        print(f"{r['tree_count']:>10d}  {r['accuracy'] * 100:>9.2f}%  {r['macro_f1'] * 100:>9.2f}%")
    print("=" * 60)

    best = max(rows, key=lambda x: x["accuracy"])
    print(f"Best accuracy: {best['accuracy'] * 100:.2f}% at {best['tree_count']} trees")
    print(f"\nCSV saved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()