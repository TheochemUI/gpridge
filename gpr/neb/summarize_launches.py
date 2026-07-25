#!/usr/bin/env python3
"""Compatibility entry point for the canonical Baker campaign scorer."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_canonical_module():
    this_file = Path(__file__).resolve()
    for parent in this_file.parents:
        candidate = parent / "bench/fireworks/scripts/summarize_launches.py"
        if candidate.is_file() and candidate.resolve() != this_file:
            break
    else:
        raise FileNotFoundError(
            "bench/fireworks/scripts/summarize_launches.py"
        )

    spec = importlib.util.spec_from_file_location(
        "baker_campaign_summarize_launches", candidate
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load canonical Baker scorer: {candidate}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_CANONICAL = _load_canonical_module()
for _name in dir(_CANONICAL):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_CANONICAL, _name)


if __name__ == "__main__":
    raise SystemExit(_CANONICAL.main())
