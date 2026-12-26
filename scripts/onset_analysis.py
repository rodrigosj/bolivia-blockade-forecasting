"""Do press features anticipate the *start* of a blockade?

Re-scores the stored corrected walk-forward predictions (``results/predictions.csv.gz``)
on days that come after a quiet spell, where persistence carries no information.

Two subsets, each with k = 1, 3 and 7 quiet days:

* ``operational``: origins ``t`` whose last k observed days (``t-k .. t-1``) had no
  blockade. Known at forecast time, so this is a subset a user could act on. Every
  positive is a blockade that was not visible at the origin.
* ``strict``: target days ``t+h`` whose previous k days had no blockade. Positives are
  exact onset days, negatives are quiet days that stayed quiet. The condition uses days
  after the origin, so this is a diagnostic stratification, not a deployable rule.

For each subset and horizon: n, positives, AUC, Brier, average precision, and paired
tests against Prophet (C1): Diebold-Mariano on squared error and a moving-block
bootstrap of the AUC difference (blocks of 28 consecutive origins, same draws for both
models). No model is refit; nothing here touches the training pipeline.

Usage: python scripts/onset_analysis.py [--reps 2000] [--seed 0]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss

from blockade_forecast.metrics import diebold_mariano

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["C6", "C7", "C3", "B4", "L1", "C1", "B3", "N2", "N1"]
TESTED = ["C6", "C7", "B4", "L1"]
KS = [1, 3, 7]
BLOCK = 28


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def quiet(y: pd.Series, dates: pd.DatetimeIndex, k: int) -> np.ndarray:
    """True where the k days strictly before each date all had y == 0 (and are observed)."""
    s = y.shift(1).rolling(k, min_periods=k).max()
    return s.reindex(dates).values == 0


def block_bootstrap(y, pa, pb, mask, reps, rng):
    """Paired moving-block bootstrap of AUC(a) - AUC(b) over consecutive origins."""
    n = len(y)
    starts = np.arange(0, n - BLOCK + 1)
    nblocks = int(np.ceil(n / BLOCK))
    out = np.empty(reps)
    for i in range(reps):
        s = rng.choice(starts, nblocks)
        idx = (s[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n]
        idx = idx[mask[idx]]
        out[i] = fast_auc(y[idx], pa[idx]) - fast_auc(y[idx], pb[idx])
    out = out[~np.isnan(out)]
    lo, hi = np.percentile(out, [2.5, 97.5])
    p = 2 * min((out <= 0).mean(), (out >= 0).mean())
    return float(lo), float(hi), float(min(p, 1.0))


def main(reps: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    daily = pd.read_csv(ROOT / "data/processed/daily_features.csv.gz", parse_dates=["Fecha_Dia"])
    y_day = daily.set_index("Fecha_Dia")["hubo_bloqueo"].astype(float).asfreq("D")
    preds = pd.read_csv(ROOT / "results/predictions.csv.gz", parse_dates=["origin"])

    metric_rows, test_rows = [], []
    for h, g in preds.groupby("h"):
        g = g.sort_values("origin").reset_index(drop=True)
        origin = pd.DatetimeIndex(g["origin"])
        target = origin + pd.Timedelta(days=h)
        # Sanity check: stored y is the target-day value.
        assert np.array_equal(g["y"].values, y_day.reindex(target).values)
        y = g["y"].values.astype(int)
        for kind in ["operational", "strict"]:
            for k in KS:
                mask = quiet(y_day, origin if kind == "operational" else target, k)
                ys = y[mask]
                base = {"subset": kind, "k": k, "h": h, "n": int(mask.sum()), "positives": int(ys.sum())}
                for m in MODELS:
                    ps = g[m].values[mask]
                    metric_rows.append(
                        {
                            **base,
                            "model": m,
                            "auc": fast_auc(ys, ps),
                            "brier": brier_score_loss(ys, ps),
                            "ap": average_precision_score(ys, ps) if ys.sum() else np.nan,
                            "mean_p": float(ps.mean()),
                            "base_rate": float(ys.mean()),
                        }
                    )
                for m in TESTED:
                    dm, dm_p = diebold_mariano(ys, g[m].values[mask], g["C1"].values[mask], h=h)
                    lo, hi, bp = block_bootstrap(y, g[m].values, g["C1"].values, mask, reps, rng)
                    diff = fast_auc(ys, g[m].values[mask]) - fast_auc(ys, g["C1"].values[mask])
                    test_rows.append(
                        {
                            **base,
                            "pair": f"{m} vs C1",
                            "auc_diff": diff,
                            "auc_diff_ci_lo": lo,
                            "auc_diff_ci_hi": hi,
                            "auc_boot_p": bp,
                            "dm_stat": dm,
                            "dm_p": dm_p,
                        }
                    )

    met = pd.DataFrame(metric_rows)
    tst = pd.DataFrame(test_rows)
    out = ROOT / "results/onset"
    out.mkdir(parents=True, exist_ok=True)
    met.round(4).to_csv(out / "onset_metrics.csv", index=False)
    tst.round(4).to_csv(out / "onset_tests.csv", index=False)
    (out / "onset_tables.md").write_text(tables_md(met, tst))
    print(f"wrote {out}/onset_metrics.csv, onset_tests.csv and onset_tables.md")


def tables_md(met: pd.DataFrame, tst: pd.DataFrame) -> str:
    lines = [
        "# Onset test: tables",
        "",
        "Generated by `scripts/onset_analysis.py` from `results/predictions.csv.gz`.",
        "",
    ]
    for kind in ["operational", "strict"]:
        for k in KS:
            s = met[(met.subset == kind) & (met.k == k)]
            t = tst[(tst.subset == kind) & (tst.k == k)]
            counts = s.groupby("h")[["n", "positives"]].first().T
            auc = s.pivot(index="model", columns="h", values="auc").loc[MODELS[:-1]]
            brier = s.pivot(index="model", columns="h", values="brier").loc[["C6", "B4", "C1", "N2"]]
            pboot = t.pivot(index="pair", columns="h", values="auc_boot_p")
            lines += [
                f"## {kind}, k = {k}",
                "",
                "Rows and positives",
                "",
                counts.to_markdown(),
                "",
                "AUC",
                "",
                auc.round(3).to_markdown(),
                "",
                "Brier",
                "",
                brier.round(3).to_markdown(),
                "",
                "Block-bootstrap p-value, AUC difference vs C1",
                "",
                pboot.round(3).to_markdown(),
                "",
            ]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.reps, a.seed)
