import numpy as np
import pandas as pd

from blockade_forecast.data import validate
from blockade_forecast.features import build_daily_table, daily_target


def _news(n_days=30, per_day=5, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = [{"date": d, "title": f"t{i}", "weight": rng.random(), "zs_score": rng.random(),
             "zs_level": int(rng.integers(0, 4))} for d in days for i in range(per_day)]
    return pd.DataFrame(rows)


def test_target_covers_event_span():
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    ev = pd.DataFrame({"start": ["2024-01-03", "2024-01-08"], "end": ["2024-01-05", None]})
    y = daily_target(ev, idx)
    assert y.tolist() == [0, 0, 1, 1, 1, 0, 0, 1, 0, 0]


def test_daily_table_is_lagged_and_valid():
    news = _news()
    emb = np.random.default_rng(1).normal(size=(len(news), 3))
    events = pd.DataFrame({"start": ["2024-01-10"], "end": ["2024-01-12"]})
    table = build_daily_table(news, emb, events)
    validate(table)
    # row for Jan 2 carries the volume of Jan 1
    assert table.loc["2024-01-02", "volumen_noticias"] == 5
    assert table.index[0] == pd.Timestamp("2024-01-02")
    # the embedding of day t is the weighted mean of day t-1 headlines
    day1 = news["date"] == pd.Timestamp("2024-01-01")
    w = news.loc[day1, "weight"].to_numpy()
    expected = (emb[day1.to_numpy()] * w[:, None]).sum(0) / w.sum()
    assert np.allclose(table.loc["2024-01-02", ["emb_0", "emb_1", "emb_2"]].to_numpy(float), expected)
