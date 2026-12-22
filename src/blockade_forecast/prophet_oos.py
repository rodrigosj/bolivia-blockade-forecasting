"""Out-of-sample Prophet forecasts used as the ``inercia_prophet`` feature.

The paper's scripts fitted Prophet on the training window and used its
*in-sample* fitted values as the feature for training rows, while test rows got
a genuine forecast. Training and test therefore saw different variables: the
in-sample value has already seen the label it is paired with.

Here every value is a genuine forecast. Prophet is refit on a rolling origin
(every ``refit_every_days``); for an origin ``r`` the feature for horizon ``h``
is the forecast for day ``r + h`` from the latest model whose training data
ends before ``r``. Training rows and test rows are built the same way.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def _fit_prophet(y: pd.Series, weekly: bool, yearly: bool):
    from prophet import Prophet

    m = Prophet(daily_seasonality=False, weekly_seasonality=weekly, yearly_seasonality=yearly)
    m.fit(pd.DataFrame({"ds": y.index, "y": y.values}))
    return m


def rolling_prophet_forecasts(
    y: pd.Series,
    horizons: list[int],
    first_fit_after_days: int = 365,
    refit_every_days: int = 7,
    weekly: bool = True,
    yearly: bool = True,
) -> pd.DataFrame:
    """Return a frame indexed by origin date with one column per horizon.

    ``out.loc[r, h]`` is the Prophet forecast of ``y[r + h]`` made with data
    strictly before the last refit date ``s <= r``. Origins before the first
    fit are NaN. Values are clipped to [0, 1].
    """
    idx = y.index
    hmax = max(horizons)
    out = pd.DataFrame(np.nan, index=idx, columns=horizons, dtype=float)
    refit_dates = idx[first_fit_after_days::refit_every_days]
    for k, s in enumerate(refit_dates):
        hist = y[y.index < s]
        model = _fit_prophet(hist, weekly, yearly)
        end = refit_dates[k + 1] if k + 1 < len(refit_dates) else idx[-1] + pd.Timedelta(days=1)
        origins = idx[(idx >= s) & (idx < end)]
        if len(origins) == 0:
            continue
        future_dates = pd.date_range(origins[0] + pd.Timedelta(days=1), origins[-1] + pd.Timedelta(days=hmax))
        fc = model.predict(pd.DataFrame({"ds": future_dates})).set_index("ds")["yhat"].clip(0, 1)
        for h in horizons:
            out.loc[origins, h] = fc.reindex(origins + pd.Timedelta(days=h)).values
    return out
