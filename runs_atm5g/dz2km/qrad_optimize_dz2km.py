#!/usr/bin/env python3
"""qrad_optimize CLI, but models resolve from runs_atm5g/dz2km/models/ (the 2 km resamplings).
Same flags as qrad_optimize.py. Run from the repo root."""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import qrad_core  # noqa: E402

qrad_core.MODELS_DIR = HERE / "models"
import qrad_optimize  # noqa: E402

if __name__ == "__main__":
    qrad_optimize.app()
