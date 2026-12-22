import numpy as np

from blockade_forecast.metrics import best_f1_threshold, diebold_mariano, f1_at, score


def test_dm_identical_forecasts_is_null():
    y = np.array([0, 1, 1, 0, 1])
    p = np.array([0.2, 0.7, 0.6, 0.3, 0.8])
    stat, pval = diebold_mariano(y, p, p)
    assert stat == 0.0 and pval == 1.0


def test_dm_sign_favours_better_forecast():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    good = np.clip(y + rng.normal(0, 0.3, 500), 0, 1)
    bad = np.full(500, 0.5)
    stat, pval = diebold_mariano(y, good, bad, h=3)
    assert stat < 0 and pval < 0.01
    stat_rev, _ = diebold_mariano(y, bad, good, h=3)
    assert np.isclose(stat_rev, -stat)


def test_score_perfect_forecast():
    y = np.array([0, 0, 1, 1])
    s = score(y, y.astype(float))
    assert s["auc"] == 1.0 and s["brier"] == 0.0 and s["bss"] == 1.0


def test_f1_threshold_and_counts():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.9])
    t = best_f1_threshold(y, p, np.arange(0.05, 0.96, 0.05))
    assert f1_at(y, p, t)["f1"] >= f1_at(y, p, 0.5)["f1"]
    assert f1_at(y, p, 0.5) == {"precision": 1.0, "recall": 0.5, "f1": 2 / 3}
