"""Launch sets: where and when balloons start. Fixed sets so every method flies the same launches."""
from __future__ import annotations

import numpy as np

from . import windows as W
from . import sim

BOX = (46.0, 54.0, 2.0, 20.0)            # launch sites are drawn in this box, on open land below 1,200 m
T0_RANGE = (18.0, 23.0)                  # launch hour after the window start (evening UTC)


def random_site(world, rng):
    while True:
        lat = rng.uniform(BOX[0], BOX[1])
        lon = rng.uniform(BOX[2], BOX[3])
        zn, ter = sim.geo_at(world.zone, world.terrain, lat, lon)
        if zn == 1 and ter < 1200.0:
            return lat, lon


def spec_seed(spec):
    """A fixed number per launch, so every method meets the same uncertain balloon and air on it."""
    wi, t0, lat, lon = spec
    return int(wi) * 100003 + int(t0 * 1000.0) * 131 + int((lat + 90.0) * 1000.0) * 17 + int((lon + 180.0) * 1000.0)


def launch_set(world, split, per_window, seed=0):
    """(window index, launch hour, lat, lon) rows. Race windows use the real site, launched at 20 UTC."""
    rng = np.random.default_rng(seed)
    out = []
    for wi in world.index(split):
        if split == "race":
            key = f"{world.names[wi][:4]}-{world.names[wi][4:6]}-{world.names[wi][6:]}"
            _, lat, lon, hour = W.RACES[key]
            out.append((int(wi), hour, lat, lon))
        else:
            for _ in range(per_window):
                lat, lon = random_site(world, rng)
                out.append((int(wi), float(rng.uniform(*T0_RANGE)), lat, lon))
    return out
