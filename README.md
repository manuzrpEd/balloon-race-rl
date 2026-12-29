# Gas balloon race RL

Reinforcement-learning pilots for the
[Gordon Bennett gas balloon race](https://en.wikipedia.org/wiki/Gordon_Bennett_Cup_(ballooning)), flown on real archived winds and
real archived forecasts.

**[Open the flight viewer](https://manuzrped.github.io/balloon-race-rl/viewer/)** to replay the flights and races in the browser.

- [Problem statement](docs/PROBLEM.md)
- [Methods](docs/METHODS.md): the simulator, the route optimiser, the learned pilot, the rivals, the final run
- [Literature and prior art](docs/LITERATURE.md)
- [Decisions and results log](docs/DECISIONS.md)

Wind data: [NOAA Global Forecast System](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast),
from [NOAA's open archive on AWS](https://registry.opendata.aws/noaa-gfs-bdp-pds/). Borders and coastlines:
[Natural Earth](https://www.naturalearthdata.com/).

![The flying area: open land, closed airspace, sea, the training launch box and the race launch sites](docs/img/region.png)

## Where it stands

The final run is complete. Its budget and its four tests were fixed in advance, and the 2026 weather was
scored once. The numbers below are on that weather; the tables are in [Methods](docs/METHODS.md#results).

![Optimiser and learned pilot at each level of uncertainty, 2026 weather](docs/img/dose_test.png)

- **Flying far alone.** The learned pilot does not beat the route optimiser. At the assumed uncertainty it is
  38 km behind, with a 95 % interval from −254 to +176 km. With a balloon known exactly the optimiser is
  clearly ahead, by 152 km.
- **Less predictable balloons.** The gap closes by 28 km per level of uncertainty (interval 6 to 52). At the
  highest level the two are level.
- **Racing rivals.** A pilot rewarded for winning wins 26.6 % of races of eight, against 12.9 % for a pilot
  with no race training. It does so by taking more risk: 29 % void flights against 7 %. Most of the gain
  comes from the reward; seeing the rivals adds about 5 points.
- **Closed airspaces.** Opening Russia, Belarus and Ukraine adds about 890 km per flight for the optimiser,
  and opening everything about 1,000 km.

```
sh scripts/run_final.sh                              # the final run, from scratch, resumable
.venv/Scripts/python scripts/final_report.py         # its tables
```
