"""Table and figure generation from canonical per-clip predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

DISPLAY = {"jump": "Jump", "run": "Run", "sit_stand": "Sit / Stand",
           "stand_still": "Stand Still", "walk": "Walk", "squat": "Squat"}


def clip_metrics(df: pd.DataFrame, classes: list[str]) -> dict:
    """Compute overall/macro/per-class/per-fold metrics from a predictions frame."""
    y_true = df["true_label"].tolist()
    y_pred = df["pred_label"].tolist()

    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")
    fold_acc = (df.assign(ok=df["true_label"] == df["pred_label"])
                  .groupby("fold_id")["ok"].mean().values)
    P, R, F1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0)

    return {
        "accuracy": acc,
        "macro_f1": mf1,
        "fold_acc": fold_acc,
        "fold_mean": float(fold_acc.mean()),
        "fold_std_pop": float(fold_acc.std(ddof=0)),
        "fold_std_smp": float(fold_acc.std(ddof=1)),
        "per_class": list(zip(classes, P, R, F1, sup)),
        "n_clips": len(y_true),
    }


def print_results_table(m: dict, title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f'{"Class":<12} {"Prec":>6} {"Recall":>7} {"F1":>6} {"n":>5}')
    for c, p, r, f, s in m["per_class"]:
        print(f"{DISPLAY.get(c, c):<12} {p:6.2f} {r:7.2f} {f:6.2f} {int(s):5d}")
    print("-" * 60)
    acc, n = m["accuracy"], m["n_clips"]
    print(f"Overall clip accuracy : {acc * 100:.2f}%   ({int(round(acc * n))}/{n})")
    print(f"Macro F1              : {m['macro_f1'] * 100:.2f}%")
    print(f"Per-fold mean         : {m['fold_mean'] * 100:.2f}%")
    print(f"Per-fold std (ddof=0) : {m['fold_std_pop'] * 100:.2f}%")
    print(f"Per-fold std (ddof=1) : {m['fold_std_smp'] * 100:.2f}%")
    print(f"Per-fold min/max      : {m['fold_acc'].min() * 100:.1f}% / "
          f"{m['fold_acc'].max() * 100:.1f}%")
    print(f"Folds at 100%         : {int((m['fold_acc'] == 1.0).sum())}")


def save_confusion_matrix(df: pd.DataFrame, classes: list[str], out_png: Path,
                          title: str) -> None:
    """Row-normalized (%) confusion-matrix heatmap → ``out_png``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    y_true = df["true_label"].tolist()
    y_pred = df["pred_label"].tolist()
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cmp = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
    labs = [DISPLAY.get(c, c) for c in classes]

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cmp, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100,
                xticklabels=labs, yticklabels=labs, cbar=True, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Confusion matrix saved → {out_png}")
    return cmp, labs
