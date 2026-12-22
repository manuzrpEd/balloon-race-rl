"""Load the downloaded windows into the stacked arrays the simulator reads."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geo
from . import windows as W

DATA = Path(__file__).resolve().parents[2] / "data"


@dataclass
class World:
    truth: np.ndarray       # (window, time, level, lat, lon, 2) int16, hundredths of m/s
    fc: np.ndarray          # (window, run, lead, level, lat, lon, 2) int16
    n_lead: np.ndarray      # (window, run) number of valid leads
    zone: np.ndarray
    terrain: np.ndarray
    names: list
    splits: list
    doy: np.ndarray         # day of year at each window's start

    def index(self, split: str) -> np.ndarray:
        return np.array([i for i, s in enumerate(self.splits) if s == split], dtype=np.int64)

    def args(self, closed):
        return self.truth, self.fc, self.n_lead, self.zone, self.terrain, np.asarray(closed, dtype=np.bool_)


def load_world(splits=None, limit=None) -> World:
    wins = [w for w in W.all_windows() if (DATA / "winds" / f"{w.name}.npz").exists()]
    if splits:
        wins = [w for w in wins if w.split in splits]
    wins = wins[:limit]
    truth, fc, nl = [], [], []
    for w in wins:
        d = np.load(DATA / "winds" / f"{w.name}.npz")
        truth.append(d["truth"])
        fc.append(d["forecast"])
        nl.append(d["n_lead"])
    zone, terrain = geo.load()
    return World(np.stack(truth), np.stack(fc), np.stack(nl).astype(np.int64), zone, terrain.astype(np.float64),
                 [w.name for w in wins], [w.split for w in wins],
                 np.array([w.start.timetuple().tm_yday for w in wins], dtype=np.float64))
