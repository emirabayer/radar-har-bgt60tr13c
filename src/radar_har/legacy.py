"""Module-level API used by the analysis scripts in ``scripts/analysis/``.

The scripts import this as ``hc`` and read (or occasionally set) the pipeline
configuration as module-level constants, e.g. ``hc.EXCLUDE_CLASSES = []``. It
exposes those constants plus thin function wrappers over :mod:`radar_har`, so a
script can tweak a global and call ``hc.load_dataset(path)`` directly. New code
can use the :mod:`radar_har` package API instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .classifiers import MODEL_DISPLAY, MODEL_KEYS  # noqa: F401  (re-export)
from .classifiers import make_models as _make_models
from .config import ALL_ACTIONS as _ALL_ACTIONS
from .config import PipelineConfig, actions_for
from .dataset import load_dataset as _load_dataset
from .dataset import n_presence as _n_presence
from .dataset import quality_ok as _quality_ok
from .feature_extraction import extract_features as _extract_features
from .loso_evaluation import run_canonical_rf_loso as _run_canonical_rf_loso
from .windowing import get_windows as _get_windows

# ── Mutable module-level config (mirrors old har_classifier globals) ──────────
ALL_ACTIONS = list(_ALL_ACTIONS)
EXCLUDE_CLASSES = ["squat"]
ACTIONS = [a for a in ALL_ACTIONS if a not in EXCLUDE_CLASSES]

_DEFAULTS = PipelineConfig()
TARGET_FS = _DEFAULTS.target_fs
MIN_PRES_FRAMES = _DEFAULTS.min_pres_frames
WINDOW_SIZE = _DEFAULTS.window_size
WINDOW_STRIDE = _DEFAULTS.window_stride
SPEED_ACTIVE_THRESHOLD = _DEFAULTS.speed_active_threshold
CHANNELS = list(_DEFAULTS.channels)
AUTOCORR_LAGS = list(_DEFAULTS.autocorr_lags)
FREQ_BANDS = list(_DEFAULTS.freq_bands)
CLIP_AGG_KEYS = list(_DEFAULTS.clip_agg_keys)


def _current_config(data_dir=None) -> PipelineConfig:
    """Build a PipelineConfig snapshot from the current module-level globals."""
    return PipelineConfig(
        data_dir=data_dir if data_dir is not None else _DEFAULTS.data_dir,
        exclude_classes=tuple(EXCLUDE_CLASSES),
        target_fs=TARGET_FS,
        min_pres_frames=MIN_PRES_FRAMES,
        window_size=WINDOW_SIZE,
        window_stride=WINDOW_STRIDE,
        speed_active_threshold=SPEED_ACTIVE_THRESHOLD,
        channels=tuple(CHANNELS),
        autocorr_lags=tuple(AUTOCORR_LAGS),
        freq_bands=tuple(FREQ_BANDS),
        clip_agg_keys=tuple(CLIP_AGG_KEYS),
    )


# ── Old-signature function wrappers ──────────────────────────────────────────
def n_presence(df: pd.DataFrame) -> int:
    return _n_presence(df)


def quality_ok(df: pd.DataFrame) -> bool:
    return _quality_ok(df, _current_config())


def get_windows(df: pd.DataFrame):
    return _get_windows(df, _current_config())


def extract_features(win: pd.DataFrame, presence_ratio: float) -> dict:
    return _extract_features(win, presence_ratio, _current_config())


def load_dataset(data_dir: str) -> list:
    # Keep ACTIONS in sync if a caller mutated EXCLUDE_CLASSES only.
    global ACTIONS
    ACTIONS = actions_for(EXCLUDE_CLASSES)
    return _load_dataset(_current_config(data_dir=data_dir))


def make_models() -> dict:
    return _make_models(_current_config())


def run_canonical_rf_loso(records: list, out_csv: str):
    return _run_canonical_rf_loso(records, _current_config(), out_csv)
