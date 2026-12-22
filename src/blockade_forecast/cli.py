"""Command line entry point.

    blockade-forecast run --config configs/default.yaml
    blockade-forecast evaluate --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .config import load_config
from .pipeline import evaluate, run


def _write(tables: dict[str, pd.DataFrame], out: Path) -> None:
    for name, t in tables.items():
        t.round(4).to_csv(out / f"{name}.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="blockade-forecast")
    ap.add_argument("command", choices=["run", "evaluate"])
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    out = Path(cfg["output_dir"])
    if args.command == "run":
        preds = run(cfg)
    else:
        preds = pd.read_csv(out / "predictions.csv.gz", parse_dates=["origin"])
    _write(evaluate(preds, cfg), out)


if __name__ == "__main__":
    main()
