# Gas balloon race RL

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25762169.svg)](https://doi.org/10.5281/zenodo.25762169)

Reinforcement-learning pilots for the
[Gordon Bennett gas balloon race](https://en.wikipedia.org/wiki/Gordon_Bennett_Cup_(ballooning)), flown on real archived winds and
real archived forecasts.

**[Open the flight viewer](https://manuzrped.github.io/balloon-race-rl/viewer/)** to replay the flights and races in the browser.

- [Problem statement](docs/PROBLEM.md)
- [Methods and results](docs/METHODS.md): the simulator, the route optimiser, the learned pilot, the rivals, the tables
- [Literature and prior art](docs/LITERATURE.md)

![The flying area: open land, closed airspace, sea, the training launch box and the race launch sites](docs/img/region.png)

## What we wanted to do

A gas balloon cannot steer. It climbs by dropping sand, descends by releasing gas, and rides whatever wind
blows at its height. Both run out. The winner of the race lands furthest from the launch site, on dry land,
outside closed airspace.

We wanted to train learning pilots for this race on real archived winds and forecasts, and use them to answer
three questions:

1. **Does learning earn its place?** Does a learned pilot land further, or fail less often, than a route
   optimiser that re-plans on each new forecast?
2. **Does rank change behaviour?** When only winning counts, does a pilot who is behind take more risk than
   one who is ahead?
3. **What do closed airspaces cost?** How much distance is lost because Russia, Belarus and Ukraine are
   closed?

## Our novelty

The setting and the questions are new; the mechanics are not. Learning agents already exist for balloons that
hold a position, reach a target or cover an area, and one shelved task in another project trains a
stratospheric balloon for maximum distance. What we did not find anywhere:

- a manned gas balloon at low altitude, with sand and gas that run out;
- the race itself: furthest landing, on dry land, outside closed airspace;
- rivals who compete, with a reward for winning only;
- counterfactuals: rule-change questions such as opening closed airspace.

How this was checked, and what could not be checked, is in [Literature and prior art](docs/LITERATURE.md).

## What we show

Everything below is measured on 2026 weather that no pilot trained on. The amount of training and the tests
were fixed before that weather was scored. The tables and intervals are in
[Methods and results](docs/METHODS.md#results).

- **The yardstick is a route optimiser.** It uses no learning. Every three hours it takes the latest
  forecast, tries several hundred flight plans through the same balloon physics, keeps the one that ends
  best even if the wind turns out somewhat different, flies three hours of it and plans again. Real crews
  lean on tools of this family: the scientists who supported the winners of the 2026 race
  [tested a trajectory optimiser, NETBAT, on it](https://usys.ethz.ch/en/news-events/news/archive/2026/09/balloon-race.html). It is a fair yardstick because it gets exactly what the learned pilot gets:
  the same launches, the same forecasts, the same balloon and the same things it cannot know in advance. If
  learning cannot beat it, learning has not earned its place.
- **The learned pilot does not beat the optimiser.** When the balloon behaves exactly as calculated, the
  optimiser is clearly ahead. As the balloon gets less predictable (a gas leak, sun and cloud, rising and
  sinking air that neither can foresee), the gap closes, and at the most unpredictable level the two are
  level. The learned pilot never gets ahead.

  ![Optimiser and learned pilot at each level of uncertainty, 2026 weather](docs/img/dose_test.png)

- **A pilot rewarded only for winning wins twice as often, and pays for it.** In races of eight it wins 27 %
  of the time, where an equal pilot would win 13 %. It gets there by taking risk: 29 % of its flights end
  void, most of them in the sea, against 7 % for a pilot trained only to fly far.
- **A pilot who believes it is behind takes more risk.** We flew the same races twice with the same pilot,
  showing it its rivals 300 km nearer than they were, then 300 km further. Believing it was ahead, it ended
  void in 21 % of flights. Believing it was behind, in 51 %, staying five hours longer in the air and flying
  past land it would otherwise have taken. A pilot rewarded for its own distance, shown the same, did not
  react. So the risk comes from the standing, as the question asked.
- **The closed airspaces cost close to half the distance.** With Russia, Belarus and Ukraine open, the
  optimiser flies about 2,000 km on average where it flies 1,100 km under the 2021 rule.
- **What this rests on.** The winds and forecasts are real. The balloon is not: its physics is built from
  first principles and is not fitted to real balloons, so distances are those of our simulator. On the
  question of optimiser against learned pilot, a difference of under 100 km in either direction would not
  have been detected.

## Run it

Wind data: [NOAA Global Forecast System](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast),
from [NOAA's open archive on AWS](https://registry.opendata.aws/noaa-gfs-bdp-pds/). Borders and coastlines:
[Natural Earth](https://www.naturalearthdata.com/).

```
.venv/Scripts/python -m gbrace.download             # winds and forecasts, resumable
sh scripts/run_final.sh                              # the final run, from scratch, resumable (about 65 hours on 4 cores)
sh scripts/run_standing.sh                           # the standing test, on the final run's pilots
.venv/Scripts/python scripts/final_report.py         # the tables
sh scripts/run_viewer.sh                             # replays the flights and builds docs/viewer/index.html
```

## The flight viewer

**[Open the flight viewer](https://manuzrped.github.io/balloon-race-rl/viewer/)**. It runs in the browser, with
nothing to install.

[![The flight viewer: a race of eight, then the optimiser against three learned pilots](docs/img/viewer.gif)](https://manuzrped.github.io/balloon-race-rl/viewer/)

It replays the flights behind these results. Press Play, or drag the time slider, and the map, the ranking and
the height chart move together. You choose:

- **Solo flight or race of eight**, from the five real race dates and sites or from 2026 weather.
- **How unpredictable the balloon is**, to watch the optimiser against the three learned pilots at each level.
- **The airspace rule**, to see where the optimiser goes when the closed countries are opened.
- **How your pilot was trained and what it believes about its rivals**, to watch it take more risk when it
  thinks it is behind.

## Citation and licence

> Sanchez, M. (2026). *Gas balloon race RL: learning pilots for the Gordon Bennett race on real archived winds*
> (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25762170

That DOI points to version 1.0.0, archived on Zenodo on 29 December 2026. The badge at the top always leads to the
latest version. The same details are in [CITATION.cff](CITATION.cff). The code is under the [MIT licence](LICENSE). The wind data and the borders are not ours and keep their own terms, listed in
[Literature and prior art](docs/LITERATURE.md#data-licences).
