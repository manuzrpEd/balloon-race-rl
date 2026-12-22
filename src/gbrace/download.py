"""Download true winds and real forecasts from NOAA's open GFS archive on AWS.

Source: s3://noaa-gfs-bdp-pds (NOAA Open Data Dissemination; open, no restrictions on use, attribution asked).
Only the wind records needed are fetched, by byte range, using each file's index.

True wind at hour h of a window is the analysis (or the 3 h forecast) of the model run nearest before h.
Forecasts are the 00 and 12 UTC runs, with lead times every 6 h.

    python -m gbrace.download            # everything, resumable
    python -m gbrace.download --limit 4  # the first four windows in priority order
"""
from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import eccodes
import numpy as np
import requests

from . import windows as W

BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
DATA = Path(__file__).resolve().parents[2] / "data"
SCALE = 100.0                       # stored as int16 hundredths of m/s
_local = threading.local()
_decode_lock = threading.Lock()


def _session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def _get(url: str, rng: tuple[int, int] | None = None, tries: int = 6) -> bytes:
    headers = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
    for k in range(tries):
        try:
            r = _session().get(url, headers=headers, timeout=60)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code == 404:
                raise FileNotFoundError(url)
        except requests.RequestException:
            pass
        time.sleep(1.5 * (k + 1))
    raise IOError(f"failed after {tries} tries: {url}")


def _url(run, lead_h: int, res: str = "1p00") -> str:
    return f"{BASE}/gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.pgrb2.{res}.f{lead_h:03d}"


def _region_index():
    lats = np.arange(W.LAT_MAX, W.LAT_MIN - 1, -1)
    lons = np.arange(W.LON_MIN, W.LON_MAX + 1)
    return 90 - lats, lons % 360


def _decode(blob: bytes) -> dict[tuple[str, int], np.ndarray]:
    """Every GRIB message in the blob, as {(short name, level): global field}."""
    out, pos = {}, 0
    with _decode_lock:
        while pos + 16 <= len(blob) and blob[pos:pos + 4] == b"GRIB":
            length = int.from_bytes(blob[pos + 8:pos + 16], "big")
            gid = eccodes.codes_new_from_message(blob[pos:pos + length])
            try:
                name = eccodes.codes_get(gid, "shortName")
                level = eccodes.codes_get(gid, "level")
                nj, ni = eccodes.codes_get(gid, "Nj"), eccodes.codes_get(gid, "Ni")
                out[(name, level)] = eccodes.codes_get_values(gid).reshape(nj, ni)
            finally:
                eccodes.codes_release(gid)
            pos += length
    return out


def wind_file(run, lead_h: int) -> np.ndarray:
    """One model file's winds on the region: int16 array (level, lat, lon, 2)."""
    url = _url(run, lead_h)
    idx = _get(url + ".idx").decode().splitlines()
    starts = [int(line.split(":")[1]) for line in idx]
    rows, cols = _region_index()
    out = np.zeros((len(W.LEVELS_HPA), rows.size, cols.size, 2), np.int16)
    for k, level in enumerate(W.LEVELS_HPA):
        iu = next(i for i, line in enumerate(idx) if f":UGRD:{level} mb:" in line)
        if f":VGRD:{level} mb:" not in idx[iu + 1]:
            raise ValueError(f"unexpected record order in {url}")
        fields = _decode(_get(url, (starts[iu], starts[iu + 2] - 1)))
        for c, name in enumerate(("u", "v")):
            f = fields[(name, level)]
            out[k, :, :, c] = np.rint(f[np.ix_(rows, cols)] * SCALE).astype(np.int16)
    return out


def _truth_source(window: W.Window, h: int):
    """The run and lead that give the true wind at hour h: analysis at 0, 6, 12, 18 UTC, else a 3 h forecast."""
    lead = h % 6
    return W.when(window, h - lead), lead


def fetch_window(window: W.Window, pool: ThreadPoolExecutor) -> Path:
    path = DATA / "winds" / f"{window.name}.npz"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for h in W.truth_hours():
        jobs[("t", h, 0)] = pool.submit(wind_file, *_truth_source(window, h))
    for c in W.cycle_hours():
        for lead in W.lead_hours(c):
            if lead == 0:
                continue                      # lead 0 is the true wind at that hour
            jobs[("f", c, lead)] = pool.submit(wind_file, W.when(window, c), lead)
    truth = np.stack([jobs[("t", h, 0)].result() for h in W.truth_hours()])
    cycles = W.cycle_hours()
    n_lead = W.MAX_LEAD_H // W.LEAD_STEP_H + 1
    fc = np.zeros((len(cycles), n_lead) + truth.shape[1:], np.int16)
    n_valid = np.zeros(len(cycles), np.int32)
    for ci, c in enumerate(cycles):
        leads = W.lead_hours(c)
        n_valid[ci] = len(leads)
        for li, lead in enumerate(leads):
            fc[ci, li] = truth[c // W.TRUTH_STEP_H] if lead == 0 else jobs[("f", c, lead)].result()
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, truth=truth, forecast=fc, n_lead=n_valid, start=window.start.isoformat(),
                        split=window.split)
    tmp.replace(path)
    return path


def fetch_static() -> Path:
    """Land mask and terrain height at 0.25 degrees on the region (from one GFS analysis)."""
    path = DATA / "static_gfs.npz"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    run = W.all_windows()[0].start
    url = _url(run, 0, "0p25")
    idx = _get(url + ".idx").decode().splitlines()
    starts = [int(line.split(":")[1]) for line in idx] + [None]
    lats = np.arange(W.LAT_MAX, W.LAT_MIN - 0.01, -0.25)
    lons = np.arange(W.LON_MIN, W.LON_MAX + 0.01, 0.25)
    rows = np.rint((90 - lats) * 4).astype(int)
    cols = np.rint((lons % 360) * 4).astype(int)
    out = {}
    for key, tag in (("land", ":LAND:surface:"), ("height", ":HGT:surface:")):
        i = next(i for i, line in enumerate(idx) if tag in line)
        end = starts[i + 1] - 1 if starts[i + 1] else starts[i] + 5_000_000
        field = next(iter(_decode(_get(url, (starts[i], end))).values()))
        out[key] = field[np.ix_(rows, cols)].astype(np.float32)
    np.savez_compressed(path, lat=lats.astype(np.float32), lon=lons.astype(np.float32), **out)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    print("static:", fetch_static(), flush=True)
    order = W.download_order()[: args.limit]
    with ThreadPoolExecutor(args.threads) as pool:
        for k, window in enumerate(order):
            t0 = time.time()
            try:
                p = fetch_window(window, pool)
                print(f"{k + 1}/{len(order)} {window.name} {window.split} {p.stat().st_size / 1e6:.1f} MB "
                      f"{time.time() - t0:.0f} s", flush=True)
            except Exception as e:                      # keep going; a rerun retries the window
                print(f"{k + 1}/{len(order)} {window.name} FAILED: {e!r}", flush=True)


if __name__ == "__main__":
    main()
