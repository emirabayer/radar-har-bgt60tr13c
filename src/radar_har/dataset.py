"""Dataset loading: raw single-target tracks → per-window feature records.

Directory layout expected under ``cfg.data_dir``::

    <subject>/<action>/<clip>.csv

Each CSV is one clip (one tracked detection per frame) with columns
``frame_id,timestamp,x,y,z,distance,azimuth,elevation,speed,state``.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .feature_extraction import extract_features
from .windowing import get_windows


def n_presence(df: pd.DataFrame) -> int:
    return int((df["state"] == "presence").sum()) if "state" in df.columns else len(df)


def quality_ok(df: pd.DataFrame, cfg: PipelineConfig) -> bool:
    """A clip is kept iff it has at least ``cfg.min_pres_frames`` presence frames."""
    return n_presence(df) >= cfg.min_pres_frames


def load_dataset(cfg: PipelineConfig, verbose: bool = True) -> list[dict]:
    """Load every clip under ``cfg.data_dir`` into per-window feature records.

    Returns a list of ``{subject, action, clip_id, features}`` dicts, one per
    window. Clip-level aggregates (20 features) are merged onto every window of
    a clip, bringing each ``features`` dict to 219 keys.
    """
    data_dir = str(cfg.data_dir)
    records: list[dict] = []
    clip_id = 0

    for person_dir in sorted(os.listdir(data_dir)):
        person_path = os.path.join(data_dir, person_dir)
        if not os.path.isdir(person_path):
            continue
        for action in cfg.actions:
            act_path = os.path.join(person_path, action)
            if not os.path.isdir(act_path):
                continue
            for fname in sorted(os.listdir(act_path)):
                if not fname.lower().endswith(".csv"):
                    continue
                fpath = os.path.join(act_path, fname)
                try:
                    df = pd.read_csv(fpath)
                    if not quality_ok(df, cfg):
                        if verbose:
                            print(f"  [SKIP]  {person_dir}/{action}/{fname}"
                                  f"  ({n_presence(df)} pres. frames)")
                        continue

                    pres_df = (df[df["state"] == "presence"].reset_index(drop=True)
                               if "state" in df.columns else df)
                    pres_ratio = len(pres_df) / len(df)
                    windows = get_windows(pres_df, cfg)

                    win_feats = [extract_features(w, pres_ratio, cfg) for w in windows]

                    clip_agg: dict = {}
                    for k in cfg.clip_agg_keys:
                        if k in win_feats[0]:
                            vals = [f[k] for f in win_feats]
                            clip_agg[f"clip_max_{k}"] = float(max(vals))
                            clip_agg[f"clip_mean_{k}"] = float(np.mean(vals))

                    for wf in win_feats:
                        records.append({
                            "subject": person_dir,
                            "action": action,
                            "clip_id": clip_id,
                            "features": {**wf, **clip_agg},
                        })
                    clip_id += 1

                except Exception as e:  # noqa: BLE001 - report and continue, as before
                    print(f"  [ERROR] {person_dir}/{action}/{fname}: {e}")

    return records
