"""Build the daily feature table from a headline-level table.

This is the step that produced ``data/processed/daily_features.csv.gz``. The
headline corpus itself is not distributed (it is scraped press text), so this
module documents and tests the transformation rather than re-running it in CI.

Input ``news``: one row per headline with columns
    date         publication date (datetime)
    title        headline text
    weight       relevance weight from the zero-shot classifier (optional)
    zs_score     zero-shot blockade score (optional)
    zs_level     zero-shot blockade level (optional)
Input ``events``: one row per road event on a critical route caused by social
conflict, with columns ``start`` and ``end`` (``end`` may be missing).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def embed_titles(titles: list[str], model_name: str = EMBEDDING_MODEL, batch_size: int = 256) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name).encode(titles, batch_size=batch_size, show_progress_bar=True)


def daily_target(events: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """1 on every day covered by at least one event (start..end, or start only if end is missing)."""
    y = pd.Series(0, index=index, name="hubo_bloqueo")
    for start, end in zip(events["start"], events["end"]):
        s = pd.Timestamp(start).floor("D")
        e = s if pd.isna(end) else pd.Timestamp(end).floor("D")
        y[(y.index >= s) & (y.index <= e)] = 1
    return y


def build_daily_table(news: pd.DataFrame, embeddings: np.ndarray, events: pd.DataFrame) -> pd.DataFrame:
    """Aggregate headlines per day, add volume features, and lag all features by one day.

    After the lag, row ``t`` holds information published on day ``t-1`` and the target of day ``t``.
    """
    news = news.copy()
    news["day"] = pd.to_datetime(news["date"]).dt.floor("D")
    index = pd.date_range(news["day"].min(), news["day"].max(), freq="D")
    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    emb = pd.DataFrame(embeddings, columns=emb_cols, index=news.index)
    w = news["weight"] if "weight" in news else pd.Series(1.0, index=news.index)
    weighted = emb.mul(w, axis=0)
    weighted["day"] = news["day"]
    sums = weighted.groupby("day").sum()
    wsum = w.groupby(news["day"]).sum().replace(0, np.nan)
    daily = sums.div(wsum, axis=0).reindex(index).fillna(0.0)

    daily["volumen_noticias"] = news.groupby("day").size().reindex(index).fillna(0)
    daily["score_bloqueo_diario"] = (
        news.groupby("day")["zs_score"].mean().reindex(index).fillna(0) if "zs_score" in news else 0.0
    )
    daily["nivel_bloqueo_max"] = (
        news.groupby("day")["zs_level"].max().reindex(index).fillna(0) if "zs_level" in news else 0.0
    )
    v = daily["volumen_noticias"]
    daily["volumen_roll_3d"] = v.rolling(3, min_periods=1).mean()
    daily["volumen_roll_7d"] = v.rolling(7, min_periods=1).mean()
    daily["delta_volumen"] = v.diff().fillna(0)
    daily["zscore_volumen"] = (v - daily["volumen_roll_7d"]) / (
        v.rolling(7, min_periods=1).std().replace(0, 1).fillna(1) + 1e-9
    )

    features = daily.shift(1)  # information from day t-1 is used at day t
    out = features.join(daily_target(events, index)).dropna()
    out.index.name = "date"
    return out
