"""Diagnostic: how much does the in-sample Prophet feature (paper protocol) change the results?

Re-runs C1, C6 and C7 with the same weekly refit as the corrected pipeline, but with the
paper's construction of ``inercia_prophet``: in-sample fitted values for training rows and a
forecast for test rows. Comparing this with ``predictions.csv.gz`` isolates the effect of the
feature fix from the change in refit frequency.

Usage: python scripts/diagnose_prophet_feature.py [configs/default.yaml]
Writes results/diagnostic_insample_prophet.csv.gz
"""

import logging
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from blockade_forecast.config import load_config
from blockade_forecast.data import feature_groups, load_daily
from blockade_forecast.models import ModelSpec, fit_predict
from blockade_forecast.prophet_oos import _fit_prophet

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def block(df, target, R, end, horizons, specs):
    hist = df[df.index < R]
    model = _fit_prophet(hist[target], True, True)
    dates = pd.date_range(hist.index[0], end + pd.Timedelta(days=max(horizons)))
    fc = model.predict(pd.DataFrame({"ds": dates})).set_index("ds")["yhat"].clip(0, 1)
    rows = []
    for h in horizons:
        tr = hist.copy()
        tr["y_h"] = tr[target].shift(-h)
        tr["inercia_prophet"] = fc.reindex(tr.index + pd.Timedelta(days=h)).values  # in-sample at r+h
        tr = tr[tr.index + pd.Timedelta(days=h) <= R - pd.Timedelta(days=1)].dropna()
        te = df[(df.index >= R) & (df.index < end)].copy()
        te["inercia_prophet"] = fc.reindex(te.index + pd.Timedelta(days=h)).values  # genuine forecast
        te["y_h"] = df[target].shift(-h).reindex(te.index).values
        out = {"origin": te.index, "h": h, "y": te["y_h"].values}
        for s in specs:
            out[s.name] = fit_predict(s, tr, tr["y_h"].values, te)
        rows.append(pd.DataFrame(out))
    return pd.concat(rows)


def main(cfg_path="configs/default.yaml"):
    cfg = load_config(cfg_path)
    target = cfg["data"]["target"]
    df = load_daily(cfg["data"]["path"], target)
    g = feature_groups(df)
    xgb = dict(cfg["xgb"])
    p = ["inercia_prophet"]
    specs = [
        ModelSpec("C1_insample", "platt_prophet", p),
        ModelSpec("C6_insample", "xgb_calibrated", g.vol + g.nlp + p, xgb),
        ModelSpec("C7_insample", "xgb_calibrated", g.vol + g.zs + g.nlp + p, xgb),
    ]
    wf = cfg["walkforward"]
    refits = df.index[df.index >= pd.Timestamp(wf["eval_start"])][:: wf["refit_every_days"]]
    ends = list(refits[1:]) + [df.index[-1] + pd.Timedelta(days=1)]
    parts = Parallel(n_jobs=wf["n_jobs"])(
        delayed(block)(df, target, R, e, cfg["horizons"], specs) for R, e in zip(refits, ends)
    )
    out = pd.concat(parts).dropna(subset=["y"])
    out.to_csv(Path(cfg["output_dir"]) / "diagnostic_insample_prophet.csv.gz", index=False)
    print(out.groupby("h").size())


if __name__ == "__main__":
    main(*sys.argv[1:2])
