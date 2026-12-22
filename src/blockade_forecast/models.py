"""Model specifications: the ablation configurations C1-C7, benchmarks and naive baselines."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .data import FeatureGroups

PROPHET_COL = "inercia_prophet"


@dataclass
class ModelSpec:
    name: str
    kind: str  # platt_prophet | xgb_calibrated | xgb | logreg | lightgbm
    features: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    description: str = ""


def lag_cols(lags: list[int]) -> list[str]:
    return [f"lag_{k}" for k in lags]


def build_specs(groups: FeatureGroups, cfg: dict, tuned: dict) -> list[ModelSpec]:
    vol, zs, nlp = groups.vol, groups.zs, groups.nlp
    p = PROPHET_COL
    lags = lag_cols(cfg["lags"])
    xgb = dict(cfg["xgb"])
    c7 = vol + zs + nlp + [p]
    specs = [
        ModelSpec("C1", "platt_prophet", [p], description="Prophet, Platt-calibrated"),
        ModelSpec("C2", "xgb_calibrated", vol, xgb, "press volume"),
        ModelSpec("C3", "xgb_calibrated", nlp, xgb, "headline embeddings"),
        ModelSpec("C4", "xgb_calibrated", vol + zs + nlp, xgb, "volume + zero-shot + embeddings"),
        ModelSpec("C5", "xgb_calibrated", vol + zs + [p], xgb, "volume + zero-shot + Prophet"),
        ModelSpec("C6", "xgb_calibrated", vol + nlp + [p], xgb, "volume + embeddings + Prophet"),
        ModelSpec("C7", "xgb_calibrated", c7, xgb, "full hybrid"),
        ModelSpec("B1", "logreg", c7, tuned["B1"], "logistic regression on C7 features"),
        ModelSpec("B2", "lightgbm", c7, tuned["B2"], "LightGBM on C7 features"),
        ModelSpec("B4", "xgb", c7 + lags, tuned["B4"], "XGBoost on C7 features + target lags"),
        ModelSpec("L1", "xgb", lags, tuned["B4"], "XGBoost on target lags only (no press)"),
    ]
    return specs


def _xgb(params: dict, y: np.ndarray) -> XGBClassifier:
    n_pos = int(y.sum())
    spw = (len(y) - n_pos) / n_pos if n_pos else 1.0
    return XGBClassifier(**{**params, "scale_pos_weight": spw})


def fit_predict(spec: ModelSpec, X_tr, y_tr, X_te) -> np.ndarray:
    """Fit ``spec`` on the training rows and return P(y=1) for the test rows."""
    y_tr = np.asarray(y_tr, int)
    if len(np.unique(y_tr)) < 2:
        return np.full(len(X_te), float(y_tr.mean()))
    Xtr = X_tr[spec.features].to_numpy(float)
    Xte = X_te[spec.features].to_numpy(float)
    if spec.kind == "platt_prophet":
        model = LogisticRegression().fit(Xtr, y_tr)
    elif spec.kind == "xgb_calibrated":
        model = CalibratedClassifierCV(_xgb(spec.params, y_tr), method="sigmoid", cv=3).fit(Xtr, y_tr)
    elif spec.kind == "xgb":
        params = {"eval_metric": "logloss", "random_state": 42, "n_jobs": 1, **spec.params}
        model = XGBClassifier(**params).fit(Xtr, y_tr)
    elif spec.kind == "logreg":
        model = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, **spec.params)
        ).fit(Xtr, y_tr)
    elif spec.kind == "lightgbm":
        from lightgbm import LGBMClassifier

        params = {"random_state": 42, "verbosity": -1, "n_jobs": 1, **spec.params}
        model = LGBMClassifier(**params).fit(Xtr, y_tr)
    else:
        raise ValueError(f"unknown model kind {spec.kind!r}")
    return model.predict_proba(Xte)[:, 1]
