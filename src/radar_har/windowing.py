"""Sliding-window segmentation of a (presence-filtered) clip."""

from __future__ import annotations

import pandas as pd

from .config import PipelineConfig


def get_windows(df: pd.DataFrame, cfg: PipelineConfig) -> list[pd.DataFrame]:
    """Split ``df`` into fixed-size sliding windows.

    Windows are ``cfg.window_size`` frames long with stride ``cfg.window_stride``.
    If the clip is shorter than one window, the whole clip is returned as a single
    window.
    """
    n = len(df)
    wins = [df.iloc[s:s + cfg.window_size].reset_index(drop=True)
            for s in range(0, n - cfg.window_size + 1, cfg.window_stride)]
    return wins if wins else [df.reset_index(drop=True)]
