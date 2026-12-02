"""Model definitions, data split and cross-validation used everywhere."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HOLDOUT_SIZE = 0.2
HOLDOUT_SEED = 2024
CV_SEED = 7
N_JOBS = 4  # more threads were slower on 90k rows
PARAMS_FILE = Path(__file__).with_name("best_params.json")


class FormulaModel(RegressorMixin, BaseEstimator):
    """The closed-form solution found in the EDA: target = col6**2 + col7. Nothing to fit."""

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return np.asarray(X["sq_6"] + X["7"], dtype=float)


DEFAULTS = {
    "random_forest": dict(n_estimators=100, min_samples_leaf=2, max_features=1.0),
    "extra_trees": dict(n_estimators=100, min_samples_leaf=2),
    "mlp": dict(hidden_layer_sizes=(128, 128, 64), batch_size=256, learning_rate_init=3e-3,
                max_iter=150, tol=1e-9, n_iter_no_change=25),
    "lightgbm": dict(n_estimators=1500, learning_rate=0.05, num_leaves=63),
    "lightgbm_linear": dict(n_estimators=1000, learning_rate=0.05, num_leaves=31, linear_tree=True),
    "xgboost": dict(n_estimators=1500, learning_rate=0.05, max_depth=6),
    "catboost": dict(iterations=3000, learning_rate=0.1, depth=6),
}


def load_best_params() -> dict:
    return json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}


def make_model(name: str, params: dict | None = None, seed: int = 0):
    """Build an unfitted model. ``params`` override the defaults."""
    p = {**DEFAULTS.get(name, {}), **(params or {})}
    if name == "mean":
        return DummyRegressor()
    if name == "formula":
        return FormulaModel()
    if name == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 3, 15)))
    if name == "random_forest":
        return RandomForestRegressor(n_jobs=N_JOBS, random_state=seed, **p)
    if name == "extra_trees":
        return ExtraTreesRegressor(n_jobs=N_JOBS, random_state=seed, **p)
    if name == "mlp":
        net = make_pipeline(StandardScaler(), MLPRegressor(random_state=seed, **p))
        return TransformedTargetRegressor(net, transformer=StandardScaler())
    if name in ("lightgbm", "lightgbm_linear"):
        import lightgbm as lgb

        return lgb.LGBMRegressor(n_jobs=N_JOBS, random_state=seed, verbose=-1, **p)
    if name == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor(n_jobs=N_JOBS, random_state=seed, **p)
    if name == "catboost":
        import catboost as cb

        return cb.CatBoostRegressor(thread_count=N_JOBS, random_seed=seed, verbose=0,
                                    allow_writing_files=False, **p)
    raise ValueError(f"unknown model {name!r}")


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def split_holdout(df: pd.DataFrame):
    """Development part (selection, tuning, CV) and a holdout that is only scored at the end."""
    dev, hold = train_test_split(df, test_size=HOLDOUT_SIZE, random_state=HOLDOUT_SEED)
    return dev, hold


def cross_validate(name, X, y, params=None, n_splits=5):
    """K-fold CV. Returns per-fold RMSE and out-of-fold predictions."""
    oof = np.zeros(len(X))
    scores = []
    for tr, va in KFold(n_splits, shuffle=True, random_state=CV_SEED).split(X):
        model = make_model(name, params).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = model.predict(X.iloc[va])
        scores.append(rmse(y.iloc[va], oof[va]))
    return np.array(scores), oof
