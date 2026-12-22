"""Benchmark hyperparameter selection on data that ends before the evaluation period.

The paper's v16/v17 scripts set the end of the tuning window to the run date,
so the grid search overlapped the evaluation period it later reported on.
Here the tuning window ends at ``tuning.end`` (before ``walkforward.eval_start``)
and is split in time: the first part trains, the last ``valid_fraction`` scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from .models import ModelSpec, fit_predict
from .walkforward import add_lags, design_matrix


def _brier(spec, designs, horizons, end, valid_fraction):
    scores = []
    for h in horizons:
        X = designs[h]
        X = X[X["target_date"] <= end].dropna()
        cut = X.index[int(len(X) * (1 - valid_fraction))]
        tr = X[X["target_date"] < cut]
        va = X[X.index >= cut]
        if len(tr) < 50 or len(va) < 20:
            continue
        p = fit_predict(spec, tr, tr["y_h"].values, va)
        scores.append(brier_score_loss(va["y_h"].astype(int), p))
    return float(np.mean(scores)) if scores else np.inf


def tune_benchmarks(df, prophet_oos, groups, cfg) -> tuple[dict, pd.DataFrame]:
    target = cfg["data"]["target"]
    tcfg = cfg["tuning"]
    end = pd.Timestamp(tcfg["end"])
    lags = cfg["lags"]
    df_l = add_lags(df, target, lags)
    designs = {h: design_matrix(df_l, prophet_oos, target, h) for h in tcfg["horizons"]}
    c7 = groups.vol + groups.zs + groups.nlp + ["inercia_prophet"]
    lag_feats = [f"lag_{k}" for k in lags]

    candidates = {
        "B1": [ModelSpec("B1", "logreg", c7, {"C": c}) for c in cfg["grids"]["logreg_C"]],
        "B2": [ModelSpec("B2", "lightgbm", c7, g) for g in cfg["grids"]["lightgbm"]],
        "B4": [ModelSpec("B4", "xgb", c7 + lag_feats, g) for g in cfg["grids"]["lag_xgb"]],
    }
    log, best = [], {}
    for name, specs in candidates.items():
        scored = [(_brier(s, designs, tcfg["horizons"], end, tcfg["valid_fraction"]), s) for s in specs]
        for b, s in scored:
            log.append({"model": name, "params": str(s.params), "valid_brier": b})
        best[name] = min(scored, key=lambda t: t[0])[1].params
    return best, pd.DataFrame(log)
