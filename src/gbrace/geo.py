"""Land, country zones and terrain on a 0.1 degree grid over the region.

Zones (one code per cell):
    0 sea            1 Europe, open         2 Russia        3 Belarus
    4 Ukraine        5 outside Europe       6 Malta, Iceland
A rule set is a tuple of seven flags saying which zones are closed. Sea is never closed to fly over;
landing there is never valid.

Borders: Natural Earth 1:50m countries (public domain). Terrain: GFS model terrain at 0.25 degrees.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np

from . import windows as W

DATA = Path(__file__).resolve().parents[2] / "data"
STEP = 0.1
NE_URL = "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip"

SEA, EUROPE, RUSSIA, BELARUS, UKRAINE, OUTSIDE, SMALL = range(7)
RULES_2021 = (False, False, True, True, True, True, True)      # the 2021 rule as reported
RULES_OPEN_EAST = (False, False, False, False, False, True, True)  # Russia, Belarus, Ukraine open
RULES_ALL_OPEN = (False, False, False, False, False, False, False)


def grid_axes():
    lats = np.round(np.arange(W.LAT_MIN, W.LAT_MAX + STEP / 2, STEP), 4)
    lons = np.round(np.arange(W.LON_MIN, W.LON_MAX + STEP / 2, STEP), 4)
    return lats, lons


def build() -> Path:
    import requests
    import shapefile
    import shapely
    from shapely.geometry import shape

    path = DATA / "geo.npz"
    if path.exists():
        return path
    raw = requests.get(NE_URL, timeout=120).content
    zf = zipfile.ZipFile(io.BytesIO(raw))
    stem = "ne_50m_admin_0_countries"
    reader = shapefile.Reader(shp=io.BytesIO(zf.read(stem + ".shp")), dbf=io.BytesIO(zf.read(stem + ".dbf")),
                              shx=io.BytesIO(zf.read(stem + ".shx")))
    fields = [f[0] for f in reader.fields[1:]]
    lats, lons = grid_axes()
    lon2, lat2 = np.meshgrid(lons, lats)
    zone = np.zeros(lat2.shape, np.int8)
    box = shapely.box(W.LON_MIN - 1, W.LAT_MIN - 1, W.LON_MAX + 1, W.LAT_MAX + 1)
    for sr in reader.iterShapeRecords():
        rec = dict(zip(fields, sr.record))
        geom = shape(sr.shape.__geo_interface__)
        if not geom.intersects(box):
            continue
        iso, cont = rec["ADM0_A3"], rec["CONTINENT"]
        code = (RUSSIA if iso == "RUS" else BELARUS if iso == "BLR" else UKRAINE if iso == "UKR"
                else SMALL if iso in ("MLT", "ISL") else EUROPE if cont == "Europe" else OUTSIDE)
        inside = shapely.contains_xy(geom, lon2, lat2)
        zone[inside] = code
    s = np.load(DATA / "static_gfs.npz")
    # terrain: nearest 0.25 degree cell (lat stored north to south)
    ri = np.clip(np.rint((s["lat"][0] - lats) / 0.25).astype(int), 0, s["lat"].size - 1)
    ci = np.clip(np.rint((lons - s["lon"][0]) / 0.25).astype(int), 0, s["lon"].size - 1)
    terrain = np.maximum(s["height"][np.ix_(ri, ci)], 0.0).astype(np.float32)
    terrain[zone == SEA] = 0.0
    np.savez_compressed(path, zone=zone, terrain=terrain, lat=lats, lon=lons)
    return path


def load():
    d = np.load(build())
    return d["zone"], d["terrain"]


if __name__ == "__main__":
    z, t = load()
    print(z.shape, {int(k): int((z == k).sum()) for k in np.unique(z)}, float(t.max()))
