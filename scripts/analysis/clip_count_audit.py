#!/usr/bin/env python3
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import os
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
DATA_DIR = Path(os.environ.get("RADAR_HAR_DATA", str(REPO_ROOT / "data" / "people")))
RESULTS_DIR = REPO_ROOT / "results"
PRIVATE_MAP = REPO_ROOT / "prev_code" / "SUBJECT_ID_MAP.PRIVATE.csv"
from radar_har import legacy as hc


import pandas as pd



TASK_DIR    = Path(__file__).resolve().parent
RESULT_PATH = RESULTS_DIR / "t2_3_clip_count_audit.csv"

# Reported totals in the current paper draft — script checks against these.
REPORTED_TOTAL_5CLASS = 844
REPORTED_TOTAL_6CLASS = 1013


# ---------------------------------------------------------------------------
# Raw-directory scanner
#
# Assumes: DATA_DIR/{subject}/{action}/*.csv  (one CSV file = one raw clip).
# If your layout differs, this is the only function to edit.
# ---------------------------------------------------------------------------

def scan_raw_counts(data_dir: Path) -> dict[tuple[str, str], int]:
    """
    Return {(subject, action): raw_clip_count} by walking the data directory.

    Expected layout:
        people/
          {subject}/
            {action}/
              clip_001.csv
              clip_002.csv
              ...

    Files with extensions .csv, .txt, .tsv, or .dat are counted as clips.
    Subdirectories directly under a subject folder that contain no further
    subdirectories are treated as action folders.
    """
    DATA_EXTENSIONS = {".csv", ".txt", ".tsv", ".dat"}
    counts: dict[tuple[str, str], int] = defaultdict(int)

    for subject_dir in sorted(data_dir.iterdir()):
        if not subject_dir.is_dir():
            continue
        subject = subject_dir.name

        children = list(subject_dir.iterdir())
        action_dirs = [c for c in children if c.is_dir()]

        if not action_dirs:
            # Flat layout: clips directly under subject dir — try to infer
            # action from filename (e.g. "walk_003.csv" → action "walk").
            for f in sorted(subject_dir.iterdir()):
                if f.suffix.lower() in DATA_EXTENSIONS:
                    parts = f.stem.rsplit("_", 1)
                    action = parts[0] if len(parts) == 2 and parts[1].isdigit() else f.stem
                    counts[(subject, action)] += 1
        else:
            for action_dir in sorted(action_dirs):
                action  = action_dir.name
                n_clips = sum(
                    1 for f in action_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in DATA_EXTENSIONS
                )
                if n_clips == 0:
                    # No data files — count any file regardless of extension.
                    n_clips = sum(1 for f in action_dir.iterdir() if f.is_file())
                counts[(subject, action)] += n_clips

    return dict(counts)


# ---------------------------------------------------------------------------
# Post-filter counts from hc.load_dataset
# ---------------------------------------------------------------------------

def scan_post_counts(records: list) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    seen_clips: set = set()
    for r in records:
        if r["clip_id"] not in seen_clips:
            seen_clips.add(r["clip_id"])
            counts[(str(r["subject"]), str(r["action"]))] += 1
    return dict(counts)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # --- raw counts (pre-filter) -------------------------------------------
    print(f"Scanning raw data directory: {DATA_DIR}\n")
    raw_counts = scan_raw_counts(DATA_DIR)

    raw_subjects = sorted({s for s, _ in raw_counts})
    raw_actions  = sorted({a for _, a in raw_counts})
    print(f"Raw directory: {len(raw_subjects)} subject(s), "
          f"{len(raw_actions)} action class(es)")
    print(f"  Subjects: {raw_subjects}")
    print(f"  Actions:  {raw_actions}")

    # --- post-filter counts (from hc.load_dataset) -------------------------
    print("\nLoading post-filter records via hc.load_dataset() ...")
    records = hc.load_dataset(str(DATA_DIR))
    if not records:
        raise RuntimeError(f"No records found under {DATA_DIR}")
    post_counts = scan_post_counts(records)

    post_subjects = sorted({s for s, _ in post_counts})
    post_actions  = sorted({a for _, a in post_counts})
    print(f"Post-filter: {len(post_subjects)} subject(s), "
          f"{len(post_actions)} action class(es)")
    print(f"  Subjects: {post_subjects}")
    print(f"  Actions:  {post_actions}")

    # Actions present in raw but absent in post-filter are the excluded class.
    excluded_actions = sorted(set(raw_actions) - set(post_actions))
    if excluded_actions:
        print(f"\nInferred excluded / ambiguous action(s): {excluded_actions}")

    # --- build full ledger -------------------------------------------------
    all_subjects = sorted(set(raw_subjects) | set(post_subjects))
    all_actions  = sorted(set(raw_actions)  | set(post_actions))

    rows = []
    for subj in all_subjects:
        for act in all_actions:
            raw  = raw_counts.get((subj, act), 0)
            post = post_counts.get((subj, act), 0)
            filtered_out = raw - post

            flag_parts = []
            if raw > 10:
                flag_parts.append("RAW>10")
            if post > raw:
                flag_parts.append("POST>RAW")        # impossible: would be a bug
            if raw == 0 and post > 0:
                flag_parts.append("RAW_MISSING")     # raw file not found
            flag = " | ".join(flag_parts)

            rows.append({
                "subject":      subj,
                "action":       act,
                "raw_count":    raw,
                "post_count":   post,
                "filtered_out": filtered_out,
                "flag":         flag,
            })

    df = pd.DataFrame(rows, columns=[
        "subject", "action", "raw_count", "post_count", "filtered_out", "flag"
    ])
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    df.to_csv(RESULT_PATH, index=False)

    # --- reconciliation summary --------------------------------------------
    total_raw_all  = df["raw_count"].sum()
    total_post_all = df["post_count"].sum()

    df_5 = df[~df["action"].isin(excluded_actions)]
    total_raw_5  = df_5["raw_count"].sum()
    total_post_5 = df_5["post_count"].sum()

    print("\n" + "=" * 65)
    print("RECONCILIATION SUMMARY")
    print("=" * 65)
    print(f"  hc.load_dataset() returned:        {len(records):5d} records total")

    # Check which reported total the loaded records match
    if len(records) == REPORTED_TOTAL_5CLASS:
        print(f"  ✓ Matches reported 5-class total  ({REPORTED_TOTAL_5CLASS})")
    elif len(records) == REPORTED_TOTAL_6CLASS:
        print(f"  ✓ Matches reported 6-class total  ({REPORTED_TOTAL_6CLASS})")
    else:
        print(f"  ✗ Matches neither reported total  "
              f"(expected {REPORTED_TOTAL_5CLASS} or {REPORTED_TOTAL_6CLASS})")

    print()
    print(f"  All-class raw total (directory):   {total_raw_all:5d}")
    print(f"  All-class post-filter total:       {total_post_all:5d}")
    print()
    print(f"  5-class raw total:                 {total_raw_5:5d}")
    print(f"  5-class post-filter total:         {total_post_5:5d}  "
          f"(paper reports {REPORTED_TOTAL_5CLASS})")
    if total_post_5 != REPORTED_TOTAL_5CLASS:
        print(f"  ✗ 5-class post-filter mismatch: "
              f"found {total_post_5}, expected {REPORTED_TOTAL_5CLASS}")
    else:
        print(f"  ✓ 5-class post-filter total matches.")

    flagged = df[df["flag"] != ""]
    print(f"\n  Flagged cells: {len(flagged)} / {len(df)}")
    if not flagged.empty:
        print()
        for _, row in flagged.iterrows():
            print(f"    {row.subject:>15s}  {row.action:<20s}  "
                  f"raw={row.raw_count}  post={row.post_count}  [{row.flag}]")
    print("=" * 65)

    # --- per-class totals --------------------------------------------------
    print("\nPer-class clip totals:")
    class_summary = df.groupby("action")[["raw_count", "post_count", "filtered_out"]].sum()
    print(class_summary.to_string())

    # --- post-filter pivot (subject × action) ------------------------------
    print("\nPost-filter clip counts (subject × action pivot):")
    pivot = df.pivot_table(
        index="subject", columns="action",
        values="post_count", aggfunc="sum"
    ).fillna(0).astype(int)
    pivot["ROW_TOTAL"] = pivot.sum(axis=1)
    print(pivot.to_string())
    print(f"\nColumn totals:\n{pivot.sum().to_string()}")

    print(f"\nLedger CSV saved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()