"""Configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and resolve relative paths against the repository root."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    root = path.resolve().parent.parent
    cfg["_root"] = str(root)
    for key in ("path",):
        p = Path(cfg["data"][key])
        if not p.is_absolute():
            cfg["data"][key] = str(root / p)
    out = Path(cfg.get("output_dir", "results"))
    cfg["output_dir"] = str(out if out.is_absolute() else root / out)
    return cfg
