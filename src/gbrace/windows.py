"""Weather windows: which five-day blocks of archived wind the project uses, and how they are split.

A window starts at 00 UTC on its date and lasts WINDOW_H hours. Launches happen in its first day,
so a flight of up to four days fits inside it.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

WINDOW_H = 120            # hours of true wind per window
TRUTH_STEP_H = 3          # spacing of the true wind fields
CYCLE_STEP_H = 12         # a new forecast every 12 h (00 and 12 UTC runs)
FIRST_CYCLE_H = 12        # first forecast run used, hours after the window start
LEAD_STEP_H = 6           # spacing of forecast lead times
MAX_LEAD_H = 96           # longest lead kept
FORECAST_DELAY_H = 5      # a run becomes usable this long after its nominal time

LEVELS_HPA = (1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500)
LAT_MAX, LAT_MIN = 72, 30          # degrees north, stored north to south
LON_MIN, LON_MAX = -30, 60         # degrees east

# European editions inside the archive (2021 onward): site, lat, lon, launch hour UTC on that date.
# 2021: 21 August about 21:30 local (FAI report). 2024: 14 September 22:30 CEST (FAI press releases).
# 2025: 5 September (FAI press release); the hour is assumed. 2026: 28 August 23:31 UTC (a team's public
# debrief page). 2022: the date is from the Wikipedia table; the real launch was at 16:00 local.
RACES = {
    "2021-08-21": ("Torun", 53.01, 18.60, 19.5),
    "2022-09-02": ("St. Gallen", 47.42, 9.37, 20.0),
    "2024-09-14": ("Munster", 51.96, 7.63, 20.5),
    "2025-09-05": ("Metz", 49.12, 6.18, 20.0),
    "2026-08-28": ("Gladbeck", 51.57, 6.99, 23.5),
}
SEASON_STARTS = ("08-11", "08-16", "08-21", "08-26", "08-31", "09-05", "09-10", "09-15", "09-20",
                 "09-25", "09-30", "10-05", "10-10")
YEARS = (2021, 2022, 2023, 2024, 2025, 2026)
# More training weather from just before and just after the race season, training years only.
# The validation and test windows are untouched.
EXTRA_TRAIN_STARTS = ("07-12", "07-17", "07-22", "07-27", "08-01", "08-06",
                      "10-15", "10-20", "10-25", "10-30", "11-04", "11-09")
TRAIN_YEARS = (2021, 2022, 2023, 2024)


@dataclass(frozen=True)
class Window:
    start: datetime
    split: str          # "train", "valid", "test" or "race"

    @property
    def name(self) -> str:
        return self.start.strftime("%Y%m%d")


def _utc(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def all_windows() -> list[Window]:
    """Race windows first, then the seasonal grid. A grid window that overlaps a race window is dropped."""
    races = [Window(_utc(d), "race") for d in RACES]
    out = list(races)
    for year in YEARS:
        for md in SEASON_STARTS:
            start = _utc(f"{year}-{md}")
            if any(abs((start - r.start).total_seconds()) < WINDOW_H * 3600 for r in races):
                continue
            split = "test" if year == 2026 else "valid" if year == 2025 else "train"
            out.append(Window(start, split))
    for year in TRAIN_YEARS:
        for md in EXTRA_TRAIN_STARTS:
            out.append(Window(_utc(f"{year}-{md}"), "train"))
    return out


def download_order() -> list[Window]:
    """Races first, then the grid interleaved across years so a partial download is still balanced."""
    wins = all_windows()
    races = [w for w in wins if w.split == "race"]
    rest = [w for w in wins if w.split != "race"]
    rest.sort(key=lambda w: (w.start.strftime("%m%d"), w.start.year))
    half = rest[::2] + rest[1::2]
    return races + half


def truth_hours() -> list[int]:
    return list(range(0, WINDOW_H + 1, TRUTH_STEP_H))


def cycle_hours() -> list[int]:
    return list(range(FIRST_CYCLE_H, WINDOW_H, CYCLE_STEP_H))


def lead_hours(cycle_h: int) -> list[int]:
    last = min(MAX_LEAD_H, WINDOW_H - cycle_h)
    return list(range(0, last + 1, LEAD_STEP_H))


def when(window: Window, hours: float) -> datetime:
    return window.start + timedelta(hours=hours)
