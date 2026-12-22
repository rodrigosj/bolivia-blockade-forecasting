import numpy as np
import pandas as pd
import pytest

from blockade_forecast.data import VOLUME_FEATURES, ZS_FEATURES


def make_daily(n_days: int = 420, n_emb: int = 4, seed: int = 0) -> pd.DataFrame:
    """Synthetic daily table with the same schema as the real one."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n_days, freq="D")
    state = np.zeros(n_days, int)
    for t in range(1, n_days):  # persistent binary process, like blockades
        state[t] = rng.random() < (0.8 if state[t - 1] else 0.15)
    df = pd.DataFrame(index=idx)
    for c in VOLUME_FEATURES + ZS_FEATURES:
        df[c] = rng.normal(size=n_days)
    for i in range(n_emb):
        df[f"emb_{i}"] = rng.normal(size=n_days) + 0.5 * np.roll(state, -1)
    df["hubo_bloqueo"] = state
    df.index.name = "date"
    return df


@pytest.fixture
def daily():
    return make_daily()
