"""Central configuration for the radar-HAR pipeline.

All tunable constants live here so that scripts, the library, and ``configs/*.yaml``
share a single source of truth. Defaults reproduce the values used for the paper's
headline results (see ``configs/default.yaml``).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

# ── Reproducibility ──────────────────────────────────────────────────────────
# Single global seed used for every estimator (random_state) and for numpy/random.
SEED = 42


def set_global_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and the hash seed for reproducibility.

    Note: tree ensembles fit with ``n_jobs=-1`` may still show sub-ULP
    floating-point ordering differences across machines/thread counts. Pass
    ``--jobs 1`` to a script for strict single-thread determinism.
    """
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)


# ── Activity classes ─────────────────────────────────────────────────────────
ALL_ACTIONS = ["jump", "run", "sit_stand", "squat", "stand_still", "walk"]

# The five-class benchmark excludes squat (see paper Section on squat physics).
FIVE_CLASS_EXCLUDE = ["squat"]
SIX_CLASS_EXCLUDE: list[str] = []


def actions_for(exclude: list[str]) -> list[str]:
    """Return the ordered action list with ``exclude`` removed."""
    return [a for a in ALL_ACTIONS if a not in exclude]


# ── Pipeline configuration ───────────────────────────────────────────────────
@dataclass(frozen=True)
class PipelineConfig:
    """All knobs for feature extraction, windowing and the LOSO protocol."""

    # Data location (directory of ``<subject>/<action>/<clip>.csv``).
    data_dir: Path = Path("data/people")

    # Class setup: which actions are excluded from this run.
    exclude_classes: tuple[str, ...] = tuple(FIVE_CLASS_EXCLUDE)

    # Signal / windowing.
    target_fs: float = 50.0
    min_pres_frames: int = 40
    window_size: int = 100
    window_stride: int = 25
    speed_active_threshold: float = 0.05

    # Feature extraction.
    channels: tuple[str, ...] = ("speed", "distance", "elevation", "azimuth", "x", "y", "z")
    autocorr_lags: tuple[int, ...] = (10, 25, 50, 75)
    freq_bands: tuple[tuple[float, float], ...] = ((0.0, 0.5), (0.5, 2.0), (2.0, 5.0))
    clip_agg_keys: tuple[str, ...] = (
        "speed_max_abs", "speed_std", "speed_impulsiveness", "speed_active_frac",
        "z_range", "z_diff_rms", "elevation_diff_rms",
        "distance_range", "z_dom_freq", "speed_q90",
    )

    # Model / reproducibility.
    seed: int = SEED
    n_jobs: int = -1

    # Random Forest (canonical, headline model).
    rf_n_estimators: int = 600
    rf_min_samples_leaf: int = 2

    @property
    def actions(self) -> list[str]:
        return actions_for(list(self.exclude_classes))

    def with_(self, **overrides) -> "PipelineConfig":
        """Return a copy with fields overridden (e.g. ``cfg.with_(n_jobs=1)``)."""
        if "data_dir" in overrides and overrides["data_dir"] is not None:
            overrides["data_dir"] = Path(overrides["data_dir"])
        return replace(self, **overrides)


def default_config() -> PipelineConfig:
    return PipelineConfig()
