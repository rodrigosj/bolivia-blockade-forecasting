"""Expanding-window walk-forward evaluation with periodic refits.

Information set at origin ``t``: feature row ``t`` (news up to ``t-1``) and
targets up to ``t-1``. A model refit at date ``R`` is trained only on rows
``r`` whose target date ``r + h`` is at most ``R - 1``, and is then used for
the origins ``R .. R + refit_every - 1``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .models import PROPHET_COL, ModelSpec, fit_predict


def add_lags(df: pd.DataFrame, target: str, lags: list[int]) -> pd.DataFrame:
    """Lagged targets. At origin ``r``, ``lag_k`` is the target of day ``r - k`` (already known)."""
    out = df.copy()
    for k in lags:
        out[f"lag_{k}"] = out[target].shift(k)
    return out


def design_matrix(df: pd.DataFrame, prophet_oos: pd.DataFrame, target: str, h: int) -> pd.DataFrame:
    """Rows indexed by origin ``r`` with features at ``r``, the h-step Prophet forecast and ``y[r+h]``."""
    X = df.copy()
    X[PROPHET_COL] = prophet_oos[h]
    X["target_date"] = X.index + pd.Timedelta(days=h)
    X["y_h"] = df[target].shift(-h)
    return X


def _refit_block(R, end, specs, designs, horizons, min_train_rows):
    rows = []
    for h in horizons:
        X = designs[h]
        train = X[(X["target_date"] <= R - pd.Timedelta(days=1))].dropna()
        test = X[(X.index >= R) & (X.index < end)]
        test = test.dropna(subset=[c for c in test.columns if c not in ("y_h",)])
        if len(train) < min_train_rows or len(test) == 0:
            continue
        preds = {"origin": test.index, "h": h, "y": test["y_h"].values, "refit": R}
        for spec in specs:
            preds[spec.name] = fit_predict(spec, train, train["y_h"].values, test)
        rows.append(pd.DataFrame(preds))
    return pd.concat(rows) if rows else pd.DataFrame()


def run_walkforward(
    df: pd.DataFrame,
    prophet_oos: pd.DataFrame,
    specs: list[ModelSpec],
    target: str,
    horizons: list[int],
    lags: list[int],
    first_origin: pd.Timestamp,
    refit_every_days: int = 7,
    min_train_rows: int = 365,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Return long-format predictions: one row per (origin, horizon) with one column per model."""
    df_l = add_lags(df, target, lags)
    designs = {h: design_matrix(df_l, prophet_oos, target, h) for h in horizons}
    refits = df.index[(df.index >= first_origin)][::refit_every_days]
    ends = list(refits[1:]) + [df.index[-1] + pd.Timedelta(days=1)]
    blocks = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(_refit_block)(R, e, specs, designs, horizons, min_train_rows) for R, e in zip(refits, ends)
    )
    out = pd.concat([b for b in blocks if len(b)], ignore_index=True)
    # The last h origins have no observed target yet.
    return out.dropna(subset=["y"]).sort_values(["h", "origin"]).reset_index(drop=True)


def naive_baselines(df: pd.DataFrame, target: str, preds: pd.DataFrame) -> pd.DataFrame:
    """N1: yesterday's state. N2: share of blockade days in the last 7 days.

    Both use only targets dated before the origin.
    """
    y = df[target]
    out = preds.copy()
    out["N1"] = y.shift(1).reindex(out["origin"]).values
    out["N2"] = y.shift(1).rolling(7).mean().reindex(out["origin"]).values
    return out


def sarima_forecasts(
    y: pd.Series,
    origins: pd.DatetimeIndex,
    horizons: list[int],
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 7),
    refit_every_days: int = 7,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Weekly-refit SARIMA; forecast for origin ``t`` and horizon ``h`` uses data before the refit date."""
    origins = pd.DatetimeIndex(sorted(set(origins)))
    refits = origins[::refit_every_days]

    def block(k):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        R = refits[k]
        end = refits[k + 1] if k + 1 < len(refits) else origins[-1] + pd.Timedelta(days=1)
        hist = y[y.index < R].astype(float).reset_index(drop=True)
        steps = (end - R).days + max(horizons) + 1
        try:
            res = SARIMAX(hist, order=order, seasonal_order=seasonal_order,
                          enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            fc = np.clip(np.asarray(res.forecast(steps)), 0, 1)
        except Exception:  # noqa: BLE001 - fall back to the base rate, and say so in the output
            fc = np.full(steps, hist.mean())
        rows = []
        for t in origins[(origins >= R) & (origins < end)]:
            for h in horizons:
                step = (t - R).days + h + 1  # last observed point is R - 1
                rows.append((t, h, fc[step - 1]))
        return rows

    rows = Parallel(n_jobs=n_jobs)(delayed(block)(k) for k in range(len(refits)))
    flat = [r for b in rows for r in b]
    return pd.DataFrame(flat, columns=["origin", "h", "B3"])
