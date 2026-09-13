"""Leave-one-subject-out (LOSO) evaluation.

Contains the shared feature-matrix builder plus the two evaluation entry points:

* :func:`run_canonical_rf_loso` — the headline single-Random-Forest pipeline that
  produces the per-clip prediction CSV behind the main results table and the
  confusion-matrix figure.
* :func:`run_loso_ablation` — one LOSO pass that fits all four models per fold and
  post-hoc evaluates all 15 model subsets (ensemble-ablation study).

Both share the identical per-fold protocol: per-fold ``StandardScaler``, NaN/inf
scrubbing, and clip-level probability averaging (a clip's prediction is the argmax
of the mean of its windows' probability vectors).
"""

from __future__ import annotations

import csv as _csv
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .classifiers import MODEL_DISPLAY, MODEL_KEYS, make_models, make_rf
from .config import PipelineConfig

# All 15 non-empty subsets of the four models: (key_tuple) → display label.
SUBSETS: dict[tuple[str, ...], str] = {}
for _r in range(1, len(MODEL_KEYS) + 1):
    for _combo in combinations(MODEL_KEYS, _r):
        SUBSETS[_combo] = " + ".join(MODEL_DISPLAY[k] for k in _combo)


def build_feature_matrix(records: list[dict]):
    """Turn window records into arrays for LOSO.

    Returns ``(X, feat_keys, y_windows, le, subjects, clip_ids, clip_meta)``.
    Feature columns are ``sorted(feature keys)`` so column order is deterministic.
    """
    feat_keys = sorted(records[0]["features"].keys())
    X = np.array([[r["features"][k] for k in feat_keys] for r in records],
                 dtype=np.float64)
    le = LabelEncoder()
    y_windows = le.fit_transform([r["action"] for r in records])
    subjects = np.array([r["subject"] for r in records])
    clip_ids = np.array([r["clip_id"] for r in records])
    clip_meta = {r["clip_id"]: (r["subject"], r["action"]) for r in records}
    return X, feat_keys, y_windows, le, subjects, clip_ids, clip_meta


def _scale_fold(X, train_mask, test_mask):
    scaler = StandardScaler()
    X_tr = np.nan_to_num(scaler.fit_transform(X[train_mask]),
                         nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(scaler.transform(X[test_mask]),
                         nan=0.0, posinf=0.0, neginf=0.0)
    return X_tr, X_te


def run_canonical_rf_loso(records: list[dict], cfg: PipelineConfig, out_csv: str):
    """Single-pass LOSO with one canonical Random Forest.

    Writes per-clip predictions (subject, fold id, clip id, true/pred label, and
    per-class probabilities) to ``out_csv`` and returns ``(clip_df, le)``.
    """
    X, feat_keys, y_windows, le, subjects, clip_ids, clip_meta = build_feature_matrix(records)
    unique_subj = sorted(set(subjects))
    classes = list(le.classes_)

    print(f"Canonical RF LOSO  |  {len(unique_subj)} subjects  |  "
          f"{len(classes)} classes  |  {len(clip_meta)} clips  |  "
          f"{len(records)} windows  |  {len(feat_keys)} features")

    rows: list[dict] = []
    for fold_id, subj in enumerate(unique_subj):
        test_mask = subjects == subj
        train_mask = ~test_mask

        X_tr, X_te = _scale_fold(X, train_mask, test_mask)
        y_tr = y_windows[train_mask]

        rf = make_rf(cfg)
        rf.fit(X_tr, y_tr)
        proba = rf.predict_proba(X_te)

        te_clip_ids = clip_ids[test_mask]
        fold_correct = fold_total = 0
        for cid in np.unique(te_clip_ids):
            m = te_clip_ids == cid
            clip_prob = proba[m].mean(axis=0)
            pred_idx = int(np.argmax(clip_prob))
            true_name = clip_meta[cid][1]
            pred_name = classes[pred_idx]
            rows.append({
                "subject": subj,
                "fold_id": fold_id,
                "clip_id": int(cid),
                "true_label": true_name,
                "pred_label": pred_name,
                **{f"proba_{c}": float(clip_prob[i]) for i, c in enumerate(classes)},
            })
            fold_total += 1
            fold_correct += int(pred_name == true_name)

        acc = fold_correct / fold_total if fold_total else 0.0
        print(f"  Fold {fold_id + 1:2d}/{len(unique_subj)}  {subj:<20}  "
              f"RF clip acc = {acc * 100:5.1f}%")

    fieldnames = ["subject", "fold_id", "clip_id", "true_label", "pred_label"] + \
                 [f"proba_{c}" for c in classes]
    with open(out_csv, "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Canonical RF per-clip predictions saved → {out_csv}  ({len(rows)} clips)")

    return pd.DataFrame(rows), le


def run_loso_ablation(records: list[dict], cfg: PipelineConfig):
    """One LOSO pass fitting all four models per fold; evaluates all 15 subsets.

    Returns ``(subset_results, le, clip_trues)``.
    """
    X, feat_keys, y_windows, le, subjects, clip_ids, clip_meta = build_feature_matrix(records)
    unique_subj = sorted(set(subjects))
    clip_trues = {cid: int(le.transform([clip_meta[cid][1]])[0]) for cid in clip_meta}

    print(f"LOSO ablation  |  {len(unique_subj)} subjects  |  {len(le.classes_)} classes  |  "
          f"{len(clip_meta)} clips  |  {len(records)} windows  |  {len(feat_keys)} features")
    print(f"Classes : {list(le.classes_)}")
    print(f"Subsets : {len(SUBSETS)} (4 singles, 6 pairs, 4 triples, 1 full)\n")

    fold_store = []
    for i, subj in enumerate(unique_subj):
        test_mask = subjects == subj
        train_mask = ~test_mask

        X_tr, X_te = _scale_fold(X, train_mask, test_mask)
        y_tr = y_windows[train_mask]

        models = make_models(cfg)
        fold_probs = {}
        for name, model in models.items():
            model.fit(X_tr, y_tr)
            fold_probs[name] = model.predict_proba(X_te)

        test_clip_ids = clip_ids[test_mask]
        fold_store.append({"probs": fold_probs, "test_clip_ids": test_clip_ids})

        avg = np.mean([fold_probs[k] for k in MODEL_KEYS], axis=0)
        preds, trues = [], []
        for cid in np.unique(test_clip_ids):
            mask = test_clip_ids == cid
            preds.append(int(np.argmax(avg[mask].mean(axis=0))))
            trues.append(clip_trues[cid])
        acc = accuracy_score(trues, preds)
        print(f"  Fold {i + 1:2d}/{len(unique_subj)}  {subj:<20}  full-ens = {acc * 100:5.1f}%")

    print("\nComputing all subset results...")
    subset_results = {}
    for subset_keys, label in SUBSETS.items():
        clip_preds_sub = {}
        for fd in fold_store:
            avg_probs = np.mean([fd["probs"][k] for k in subset_keys], axis=0)
            for cid in np.unique(fd["test_clip_ids"]):
                mask = fd["test_clip_ids"] == cid
                clip_preds_sub[cid] = int(np.argmax(avg_probs[mask].mean(axis=0)))

        all_cids = sorted(clip_preds_sub)
        y_true_all = [clip_trues[c] for c in all_cids]
        y_pred_all = [clip_preds_sub[c] for c in all_cids]
        subset_results[subset_keys] = {
            "label": label,
            "acc": accuracy_score(y_true_all, y_pred_all),
            "f1": f1_score(y_true_all, y_pred_all, average="macro"),
            "y_true": y_true_all,
            "y_pred": y_pred_all,
        }

    return subset_results, le, clip_trues
