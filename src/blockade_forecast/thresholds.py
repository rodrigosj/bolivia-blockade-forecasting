"""Decision thresholds chosen without looking at the predictions they are applied to.

The paper picked the F1-optimal threshold on the same out-of-sample set it then
reported F1, precision and recall on (0.39 for C6 at H+1). That number is an
upper bound, not something an operator could have used. Here the threshold for
origin ``t`` is the F1-optimal cut over predictions whose target date is
already in the past at ``t``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import best_f1_threshold


def expanding_thresholds(
    preds: pd.DataFrame, model: str, h: int, grid: np.ndarray, min_resolved: int = 180
) -> pd.Series:
    """Threshold per origin for one model and horizon (NaN until ``min_resolved`` predictions exist)."""
    d = preds[preds["h"] == h].sort_values("origin")
    origins = d["origin"].to_numpy()
    target_dates = origins + np.timedelta64(h, "D")
    y = d["y"].to_numpy()
    p = d[model].to_numpy()
    out = np.full(len(d), np.nan)
    last_n, last_t = -1, np.nan
    for i, t in enumerate(origins):
        n = int(np.searchsorted(target_dates, t, side="left"))  # target dates < t are resolved
        if n < min_resolved:
            continue
        if n != last_n:  # recompute only when new outcomes arrived
            last_t = best_f1_threshold(y[:n], p[:n], grid)
            last_n = n
        out[i] = last_t
    return pd.Series(out, index=d.index)
