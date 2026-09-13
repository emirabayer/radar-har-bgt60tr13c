"""Model definitions.

The canonical headline model is a single Random Forest (:func:`make_rf`). The
four-model pool (:func:`make_models`) is used only for the ensemble-ablation study.
"""

from __future__ import annotations

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from .config import PipelineConfig

# Ordered model keys used for all subset iteration in the ablation study.
MODEL_KEYS = ["lgbm", "xgb", "rf", "et"]
MODEL_DISPLAY = {
    "lgbm": "LightGBM",
    "xgb": "XGBoost",
    "rf": "Random Forest",
    "et": "Extra Trees",
}


def make_rf(cfg: PipelineConfig) -> RandomForestClassifier:
    """The canonical Random Forest used for the headline LOSO result."""
    return RandomForestClassifier(
        n_estimators=cfg.rf_n_estimators,
        min_samples_leaf=cfg.rf_min_samples_leaf,
        class_weight="balanced",
        random_state=cfg.seed,
        n_jobs=cfg.n_jobs,
    )


def make_models(cfg: PipelineConfig) -> dict:
    """The four-classifier pool for the ensemble-ablation study.

    LightGBM and XGBoost are imported lazily so the core pipeline (RF/ExtraTrees)
    does not hard-depend on them.
    """
    import lightgbm as lgb
    import xgboost as xgb

    return {
        "lgbm": lgb.LGBMClassifier(
            n_estimators=800, num_leaves=127, min_child_samples=3,
            learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", random_state=cfg.seed, verbose=-1,
        ),
        "xgb": xgb.XGBClassifier(
            n_estimators=800, max_depth=7, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", random_state=cfg.seed, verbosity=0,
        ),
        "rf": RandomForestClassifier(
            n_estimators=600, min_samples_leaf=2,
            class_weight="balanced", random_state=cfg.seed, n_jobs=cfg.n_jobs,
        ),
        "et": ExtraTreesClassifier(
            n_estimators=600, min_samples_leaf=2,
            class_weight="balanced", random_state=cfg.seed, n_jobs=cfg.n_jobs,
        ),
    }
