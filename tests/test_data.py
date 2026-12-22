import pytest

from blockade_forecast.data import feature_groups, validate


def test_valid_table_passes(daily):
    validate(daily)
    g = feature_groups(daily)
    assert g.nlp == [f"emb_{i}" for i in range(4)]


def test_gap_in_dates_is_rejected(daily):
    with pytest.raises(ValueError, match="gap-free"):
        validate(daily.drop(daily.index[10]))


def test_non_binary_target_is_rejected(daily):
    daily.iloc[0, daily.columns.get_loc("hubo_bloqueo")] = 2
    with pytest.raises(ValueError, match="binary"):
        validate(daily)


def test_nan_feature_is_rejected(daily):
    daily.iloc[5, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        validate(daily)
