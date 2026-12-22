"""Export the paper's (v17) cached walk-forward results to a plain CSV.

Usage:
    python scripts/export_original_results.py walkforward_c1c7_resultados.pkl \
        walkforward_benchmarks_resultados.pkl results/original_v17_predictions.csv.gz

The pickles are the cache files written by the original script; they are not
part of this repository. Only open pickles you produced yourself.
"""

import pickle
import sys

import pandas as pd


def main(c1c7_path, bench_path, out_path):
    with open(c1c7_path, "rb") as fh:
        wf = pickle.load(fh)
    with open(bench_path, "rb") as fh:
        bench = pickle.load(fh)["resultados_bench"]
    frames = []
    for h, origins in wf["fechas_eval"].items():
        d = pd.DataFrame({"origin": pd.to_datetime(origins), "h": h, "y": wf["targets_reales"][h]})
        for c in [f"C{i}" for i in range(1, 8)]:
            d[c] = wf["resultados"][c][h]
        for b in ["B1", "B2", "B3", "B4"]:
            d[b] = bench[b][h]
        frames.append(d)
    pd.concat(frames, ignore_index=True).to_csv(out_path, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
