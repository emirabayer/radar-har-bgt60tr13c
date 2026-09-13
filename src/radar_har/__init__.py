"""radar_har — Cross-subject HAR on the Infineon BGT60TR13C 60 GHz FMCW radar.

Presence-aware windowed feature pipeline (219-dim) + per-fold StandardScaler +
Random Forest, evaluated with leave-one-subject-out cross-validation.
"""

from __future__ import annotations

from .config import (PipelineConfig, actions_for, default_config,
                     set_global_seed, SEED)
from .dataset import load_dataset, n_presence, quality_ok
from .feature_extraction import extract_features
from .windowing import get_windows
from .classifiers import make_models, make_rf, MODEL_KEYS, MODEL_DISPLAY
from .loso_evaluation import (build_feature_matrix, run_canonical_rf_loso,
                              run_loso_ablation, SUBSETS)

__all__ = [
    "PipelineConfig", "actions_for", "default_config", "set_global_seed", "SEED",
    "load_dataset", "n_presence", "quality_ok",
    "extract_features", "get_windows",
    "make_models", "make_rf", "MODEL_KEYS", "MODEL_DISPLAY",
    "build_feature_matrix", "run_canonical_rf_loso", "run_loso_ablation", "SUBSETS",
]

__version__ = "1.0.0"
