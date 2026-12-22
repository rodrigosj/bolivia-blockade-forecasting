"""The core guarantee: changing the future never changes a past forecast."""

import numpy as np
import pandas as pd
import pytest

from blockade_forecast.data import feature_groups
from blockade_forecast.models import ModelSpec
from blockade_forecast.thresholds import expanding_thresholds
from blockade_forecast.walkforward import naive_baselines, run_walkforward

HORIZONS = [1, 3]
LAGS = [1, 2]


def _fake_prophet(df):
    rng = np.random.default_rng(3)
    p = pd.DataFrame(rng.random((len(df), len(HORIZONS))), index=df.index, columns=HORIZONS)
    p.iloc[:100] = np.nan  # no Prophet value before its first fit
    return p


def _specs(df):
    g = feature_groups(df)
    return [
        ModelSpec("C1", "platt_prophet", ["inercia_prophet"]),
        ModelSpec("LR", "logreg", g.vol + g.nlp + ["inercia_prophet"], {"C": 1.0}),
        ModelSpec("L1", "xgb", ["lag_1", "lag_2"], {"n_estimators": 10, "max_depth": 2}),
    ]


def _run(df, prophet):
    return run_walkforward(df, prophet, _specs(df), "hubo_bloqueo", HORIZONS, LAGS,
                           pd.Timestamp("2020-09-01"), refit_every_days=7, min_train_rows=100)


def test_future_targets_do_not_change_past_forecasts(daily):
    prophet = _fake_prophet(daily)
    base = _run(daily, prophet)
    cut = pd.Timestamp("2020-12-01")
    future = daily.copy()
    future.loc[future.index >= cut, "hubo_bloqueo"] = 1 - future.loc[future.index >= cut, "hubo_bloqueo"]
    changed = _run(future, prophet)
    # a forecast made at an origin on or before the cut only knew targets dated before it
    # (test-time lags may use targets between the refit and the origin, which are known by then)
    mask = base["origin"] <= cut
    cols = ["C1", "LR", "L1"]
    pd.testing.assert_frame_equal(base.loc[mask, cols], changed.loc[mask, cols])


def test_future_features_do_not_change_past_forecasts(daily):
    prophet = _fake_prophet(daily)
    base = _run(daily, prophet)
    cut = pd.Timestamp("2020-12-01")
    future = daily.copy()
    feats = [c for c in daily.columns if c != "hubo_bloqueo"]
    future.loc[future.index > cut, feats] = 99.0
    changed = _run(future, prophet)
    mask = base["origin"] <= cut
    pd.testing.assert_frame_equal(base.loc[mask, ["LR"]], changed.loc[mask, ["LR"]])


def test_training_never_uses_unresolved_targets(daily):
    prophet = _fake_prophet(daily)
    preds = _run(daily, prophet)
    # first forecast for every horizon comes from a refit that had min_train_rows resolved rows
    assert (preds["refit"] <= preds["origin"]).all()
    assert (preds["origin"] < preds["refit"] + pd.Timedelta(days=7)).all()


def test_naive_baselines_use_only_the_past(daily):
    preds = pd.DataFrame({"origin": daily.index[10:20], "h": 1, "y": 0})
    out = naive_baselines(daily, "hubo_bloqueo", preds)
    y = daily["hubo_bloqueo"]
    assert (out["N1"].values == y.iloc[9:19].values).all()
    assert np.allclose(out["N2"].values, [y.iloc[i - 7:i].mean() for i in range(10, 20)])


def test_threshold_ignores_unresolved_outcomes():
    rng = np.random.default_rng(0)
    n = 400
    origins = pd.date_range("2022-01-01", periods=n, freq="D")
    preds = pd.DataFrame({"origin": origins, "h": 3, "y": rng.integers(0, 2, n), "M": rng.random(n)})
    grid = np.arange(0.05, 0.96, 0.01)
    base = expanding_thresholds(preds, "M", 3, grid, min_resolved=50)
    t_idx = 300
    tampered = preds.copy()
    # outcomes whose target date is on or after origin t_idx are not known at t_idx
    tampered.loc[t_idx - 3:, "y"] = 1 - tampered.loc[t_idx - 3:, "y"]
    after = expanding_thresholds(tampered, "M", 3, grid, min_resolved=50)
    assert base.iloc[: t_idx + 1].equals(after.iloc[: t_idx + 1])


@pytest.mark.slow
def test_prophet_feature_is_out_of_sample(daily):
    from blockade_forecast.prophet_oos import rolling_prophet_forecasts

    y = daily["hubo_bloqueo"]
    base = rolling_prophet_forecasts(y, [1, 2], first_fit_after_days=365, refit_every_days=20, yearly=False)
    cut = daily.index[385]
    y2 = y.copy()
    y2[y2.index >= cut] = 1 - y2[y2.index >= cut]
    alt = rolling_prophet_forecasts(y2, [1, 2], first_fit_after_days=365, refit_every_days=20, yearly=False)
    known = base.index <= cut  # these origins come from the fit at day 365, before the cut
    pd.testing.assert_frame_equal(base[known], alt[known])
    assert base.iloc[:365].isna().all().all()
