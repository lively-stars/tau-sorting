#!/usr/bin/env python3
"""Write the 12 campaign atmospheres resampled to a uniform 2 km grid into runs_atm5g/dz2km/models/
(log rho, log p and T linear in z; same z range). Same names as models/, so trees and plans carry over."""

import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
DZ = 2.0e5
ATMS = ["G2_1D", "K4_p05"] + [f"mean_atmosphere_group_{i:02d}" for i in range(1, 11)]

(HERE / "models").mkdir(exist_ok=True)
for atm in ATMS:
    a = np.loadtxt(REPO / f"models/{atm}.dat")[::-1]  # z ascending
    z = a[:, 0]
    zn = np.arange(z[0], z[-1] + 1.0, DZ)
    b = np.column_stack(
        [
            zn,
            np.exp(np.interp(zn, z, np.log(a[:, 1]))),
            np.exp(np.interp(zn, z, np.log(a[:, 2]))),
            np.interp(zn, z, a[:, 3]),
        ]
    )[::-1]
    np.savetxt(
        HERE / "models" / f"{atm}.dat", b, header="z mean_density mean_pressure mean_temperature (2 km resampling)"
    )
    print(atm, len(zn))
