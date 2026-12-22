"""End-to-end experiment: Prophet feature, tuning, walk-forward, evaluation."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data import feature_groups, load_daily
from .metrics import diebold_mariano, f1_at, score
from .models import build_specs
from .prophet_oos import rolling_prophet_forecasts
from .thresholds import expanding_thresholds
from .tuning import tune_benchmarks
from .walkforward import naive_baselines, run_walkforward, sarima_forecasts

log = logging.getLogger(__name__)

DM_PAIRS = [
    ("C6", "C1", "Do embeddings add over Prophet?"),
    ("C7", "C1", "Does the full hybrid beat Prophet?"),
    ("C7", "C6", "Does zero-shot add over Prophet + embeddings?"),
    ("C6", "N2", "Does the hybrid beat the 7-day naive rate?"),
    ("C7", "L1", "Does the hybrid beat target lags alone?"),
    ("B4", "L1", "Does press + Prophet add over target lags?"),
    ("C7", "B3", "Hybrid vs SARIMA"),
]


def run(cfg: dict) -> pd.DataFrame:
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    target = cfg["data"]["target"]
    horizons = cfg["horizons"]
    df = load_daily(cfg["data"]["path"], target)
    groups = feature_groups(df)

    pcache = out / "prophet_oos.csv.gz"
    if pcache.exists():
        prophet_oos = pd.read_csv(pcache, index_col=0, parse_dates=True)
        prophet_oos.columns = [int(c) for c in prophet_oos.columns]
    else:
        pc = cfg["prophet"]
        log.info("fitting rolling-origin Prophet")
        prophet_oos = rolling_prophet_forecasts(
            df[target], horizons, pc["first_fit_after_days"], pc["refit_every_days"],
            pc["weekly_seasonality"], pc["yearly_seasonality"],
        )
        prophet_oos.to_csv(pcache)

    tuned, tuning_log = tune_benchmarks(df, prophet_oos, groups, cfg)
    tuning_log.to_csv(out / "tuning_log.csv", index=False)
    (out / "tuned_params.json").write_text(json.dumps(tuned, indent=2))

    specs = build_specs(groups, cfg, tuned)
    wf = cfg["walkforward"]
    log.info("walk-forward with %d models", len(specs))
    preds = run_walkforward(
        df, prophet_oos, specs, target, horizons, cfg["lags"], pd.Timestamp(wf["eval_start"]),
        wf["refit_every_days"], wf["min_train_rows"], wf["n_jobs"],
    )
    preds = naive_baselines(df, target, preds)
    if cfg.get("sarima", {}).get("enabled", False):
        s = cfg["sarima"]
        sar = sarima_forecasts(df[target], pd.DatetimeIndex(preds["origin"].unique()), horizons,
                               tuple(s["order"]), tuple(s["seasonal_order"]),
                               wf["refit_every_days"], wf["n_jobs"])
        preds = preds.merge(sar, on=["origin", "h"], how="left")
    preds.to_csv(out / "predictions.csv.gz", index=False)
    return preds


def model_columns(preds: pd.DataFrame) -> list[str]:
    return [c for c in preds.columns if c not in ("origin", "h", "y", "refit")]


def evaluate(preds: pd.DataFrame, cfg: dict, eval_start: str | None = None) -> dict[str, pd.DataFrame]:
    eval_start = pd.Timestamp(eval_start or cfg["walkforward"]["eval_start"])
    preds = preds.copy()
    preds["origin"] = pd.to_datetime(preds["origin"])
    models = model_columns(preds)
    tc = cfg["threshold"]
    grid = np.arange(tc["grid_start"], tc["grid_stop"] + 1e-9, tc["grid_step"])

    rows, thr_rows = [], []
    for h in sorted(preds["h"].unique()):
        d = preds[(preds["h"] == h)]
        ev = d[d["origin"] >= eval_start].dropna(subset=models)
        for m in models:
            rows.append({"model": m, "h": h, **score(ev["y"], ev[m])})
            thr = expanding_thresholds(d, m, h, grid, tc["min_resolved"])
            dd = d.assign(thr=thr)
            dd = dd[(dd["origin"] >= eval_start) & dd["thr"].notna()]
            pred = (dd[m] >= dd["thr"]).astype(float)
            r = f1_at(dd["y"], pred, 0.5)
            thr_rows.append({"model": m, "h": h, "n": len(dd),
                             "threshold_median": float(dd["thr"].median()), **r})
        base = ev["y"].mean()
        thr_rows.append({"model": "all_positive", "h": h, "n": len(ev), "threshold_median": 0.0,
                         "precision": base, "recall": 1.0, "f1": 2 * base / (1 + base)})

    dm_rows = []
    for h in sorted(preds["h"].unique()):
        ev = preds[(preds["h"] == h) & (preds["origin"] >= eval_start)].dropna(subset=models)
        for a, b, q in DM_PAIRS:
            if a in ev and b in ev:
                stat, p = diebold_mariano(ev["y"], ev[a], ev[b], h)
                dm_rows.append({"pair": f"{a} vs {b}", "question": q, "h": h, "dm_stat": stat, "p_value": p})

    return {
        "metrics": pd.DataFrame(rows),
        "classification": pd.DataFrame(thr_rows),
        "diebold_mariano": pd.DataFrame(dm_rows),
    }
