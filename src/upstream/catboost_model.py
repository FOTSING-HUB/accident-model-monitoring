# Source: team project "road-accident-severity" (ESILV), commit f9b60d2
#   https://github.com/Sharankohli/road-accident-severity/blob/f9b60d2/src/models/catboost_model.py
#   feature lists from .../blob/f9b60d2/src/features/preprocess.py
# Original authors: SONG Haoyu (M4, CatBoost pipeline); Xinyu ZHU (M2, feature lists)
# Reused for the personal extension "accident-model-monitoring" (Dan Fotsing).
# Changes: feature lists copied here instead of imported; the candidate search
#          is removed and the default settings are the team's final ones
#          (depth8_fast: depth 8, learning rate 0.1, 500 trees, l2_leaf_reg 5,
#          Plain boosting, balanced classes, seed 42).
# The team repository has no licence: ask teammates before publishing this code.
"""Native categorical CatBoost pipeline; all fitted state stays inside folds."""
import numpy as np
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE

NUMERIC_FEATURES = [
    "age", "hour", "weekend", "night", "belt_or_helmet_recorded",
    "equipment_none", "is_overseas", "nbv", "vma",
]

CATEGORICAL_FEATURES = [
    "place", "catu", "sexe", "trajet", "secu1", "secu2", "locp", "actp", "etatp",
    "mois", "weekday", "lum", "dep", "agg", "int", "atm", "col", "catr", "circ",
    "vosp", "prof", "plan", "surf", "infra", "situ", "senc", "obs", "obsm", "choc",
    "manv", "motor", "road_user",
]

# The team's selected final model ("depth8_fast").
FINAL_PARAMS = dict(iterations=500, depth=8, learning_rate=0.1, l2_leaf_reg=5,
                    boosting_type="Plain", auto_class_weights="Balanced",
                    random_seed=RANDOM_STATE)


class CatBoostFrame(TransformerMixin, BaseEstimator):
    """Stateless schema conversion, with native numeric NaNs and string categories."""
    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
        return self

    def transform(self, X):
        frame = X[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
        for col in NUMERIC_FEATURES:
            frame[col] = frame[col].astype(float)
        for col in CATEGORICAL_FEATURES:
            frame[col] = frame[col].astype('string').fillna('__MISSING__').astype(str)
        return frame

    def get_feature_names_out(self, input_features=None):
        return np.array(NUMERIC_FEATURES + CATEGORICAL_FEATURES)


def catboost_pipeline(**params):
    settings = dict(loss_function='Logloss', eval_metric='PRAUC',
                    thread_count=4, verbose=False, allow_writing_files=False,
                    cat_features=tuple(CATEGORICAL_FEATURES), **FINAL_PARAMS)
    settings.update(params)
    return Pipeline([('prep', CatBoostFrame()), ('model', CatBoostClassifier(**settings))])
