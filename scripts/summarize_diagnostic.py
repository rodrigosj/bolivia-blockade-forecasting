"""Three-way comparison on the same origins: preprint (daily refit, in-sample Prophet feature),
weekly refit with the in-sample feature, and weekly refit with the out-of-sample feature.

Usage: python scripts/summarize_diagnostic.py   -> results/diagnostic_summary.csv / .md
"""

from pathlib import Path

import pandas as pd

from blockade_forecast.metrics import diebold_mariano, score

R = Path("results")
old = pd.read_csv(R / "original_v17_predictions.csv.gz", parse_dates=["origin"])
new = pd.read_csv(R / "predictions.csv.gz", parse_dates=["origin"])
ins = pd.read_csv(R / "diagnostic_insample_prophet.csv.gz", parse_dates=["origin"])
keys = new[["origin", "h"]].merge(old[["origin", "h"]]).merge(ins[["origin", "h"]])
old, new, ins = (d.merge(keys) for d in (old, new, ins))

rows = []
for m in ["C1", "C6", "C7"]:
    for h in sorted(keys["h"].unique()):
        for label, d, col in [("paper: daily, in-sample", old, m),
                              ("weekly, in-sample", ins, f"{m}_insample"),
                              ("weekly, out-of-sample (corrected)", new, m)]:
            dd = d[d["h"] == h]
            s = score(dd["y"], dd[col])
            rows.append({"model": m, "h": h, "protocol": label, "auc": s["auc"], "brier": s["brier"]})
tab = pd.DataFrame(rows)
tab.round(4).to_csv(R / "diagnostic_summary.csv", index=False)

dm = []
for h in sorted(keys["h"].unique()):
    d = ins[ins["h"] == h]
    stat, p = diebold_mariano(d["y"], d["C6_insample"], d["C1_insample"], h)
    dm.append({"h": h, "C6_vs_C1_weekly_insample_stat": round(stat, 2), "p": round(p, 4)})
dm = pd.DataFrame(dm)

lines = []
for metric in ["auc", "brier"]:
    t = tab.pivot_table(index=["model", "protocol"], columns="h", values=metric)
    lines += [f"### {metric.upper()}", "", t.round(3).to_markdown(), ""]
lines += ["### DM test C6 vs C1, weekly refit, in-sample feature", "", dm.to_markdown(index=False)]
(R / "diagnostic_summary.md").write_text("\n".join(lines))
print("\n".join(lines))
