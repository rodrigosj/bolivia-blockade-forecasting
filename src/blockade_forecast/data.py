"""Loading and validating the daily feature table.

Row ``t`` of the table holds features built from news published on day ``t-1``
(the shift is applied when the table is built, see ``features.py``) and the
target for day ``t``. So at forecast origin ``t`` the row ``t`` features are
known, and targets are known up to ``t-1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

VOLUME_FEATURES = [
    "volumen_noticias",
    "volumen_roll_3d",
    "volumen_roll_7d",
    "delta_volumen",
    "zscore_volumen",
]
ZS_FEATURES = ["score_bloqueo_diario", "nivel_bloqueo_max"]
EMB_PREFIX = "emb_"


@dataclass(frozen=True)
class FeatureGroups:
    vol: list[str]
    zs: list[str]
    nlp: list[str]


def load_daily(path: str, target: str = "hubo_bloqueo") -> pd.DataFrame:
    """Read the daily table and check that it is a complete daily series."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "date"
    validate(df, target)
    return df


def validate(df: pd.DataFrame, target: str = "hubo_bloqueo") -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("index must be a DatetimeIndex")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("index must be sorted and unique")
    gaps = df.index.to_series().diff().dropna()
    if not (gaps == pd.Timedelta(days=1)).all():
        raise ValueError("index must be a gap-free daily series")
    if target not in df.columns:
        raise ValueError(f"missing target column {target!r}")
    if not set(np.unique(df[target])) <= {0, 1}:
        raise ValueError("target must be binary 0/1")
    missing = [c for c in VOLUME_FEATURES + ZS_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    if df.drop(columns=[target]).isna().any().any():
        raise ValueError("features contain NaN")


def feature_groups(df: pd.DataFrame) -> FeatureGroups:
    nlp = [c for c in df.columns if c.startswith(EMB_PREFIX)]
    return FeatureGroups(vol=list(VOLUME_FEATURES), zs=list(ZS_FEATURES), nlp=nlp)
