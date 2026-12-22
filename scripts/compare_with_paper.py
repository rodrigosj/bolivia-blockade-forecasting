"""Compare the corrected walk-forward with the paper's original results on the same origins.

Usage: python scripts/compare_with_paper.py [configs/default.yaml]
Writes results/comparison.csv and results/comparison.md.
"""

import sys
from pathlib import Path

import pandas as pd

from blockade_forecast.config import load_config
from blockade_forecast.pipeline import evaluate

MODELS = ["C1", "C5", "C6", "C7", "B1", "B2", "B3", "B4", "L1", "N1", "N2"]


def main(cfg_path="configs/default.yaml"):
    cfg = load_config(cfg_path)
    out = Path(cfg["output_dir"])
    new = pd.read_csv(out / "predictions.csv.gz", parse_dates=["origin"])
    old = pd.read_csv(out / "original_v17_predictions.csv.gz", parse_dates=["origin"])
    # score both on exactly the same (origin, h) pairs
    keys = new[["origin", "h"]].merge(old[["origin", "h"]])
    keys = keys[keys["origin"] >= pd.Timestamp(cfg["walkforward"]["eval_start"])]
    new = new.merge(keys)
    old = old.merge(keys).merge(new[["origin", "h", "N1", "N2"]], on=["origin", "h"])
    ev_new, ev_old = evaluate(new, cfg), evaluate(old, cfg)

    m_new = ev_new["metrics"].assign(version="corrected")
    m_old = ev_old["metrics"].assign(version="paper_v17")
    c_new = ev_new["classification"].assign(version="corrected")
    c_old = ev_old["classification"].assign(version="paper_v17")
    both = pd.concat([m_old, m_new])
    both = both.merge(pd.concat([c_old, c_new])[["model", "h", "version", "f1", "precision", "recall"]],
                      on=["model", "h", "version"], how="left")
    both.round(4).to_csv(out / "comparison.csv", index=False)

    lines = [f"Origins scored: {keys['origin'].min().date()} to {keys['origin'].max().date()} "
             f"({keys['origin'].nunique()} days)", ""]
    for metric in ["auc", "brier"]:
        sub = both[both["model"].isin(MODELS)]
        t = sub.pivot_table(index=["model", "version"], columns="h", values=metric)
        lines += [f"### {metric.upper()}", "", t.round(3).to_markdown(), ""]
    (out / "comparison.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:2])
