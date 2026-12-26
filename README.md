# Gas balloon race RL

Reinforcement-learning pilots for the
[Gordon Bennett gas balloon race](https://en.wikipedia.org/wiki/Gordon_Bennett_Cup_(ballooning)), flown on real archived winds and
real archived forecasts. Private project.

- [Problem statement](docs/PROBLEM.md)
- [Methods](docs/METHODS.md): the simulator, the route optimiser, the learned pilot, the rivals, the final run
- [Literature and prior art](docs/LITERATURE.md)
- [Decisions and results log](docs/DECISIONS.md)

Wind data: [NOAA Global Forecast System](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast),
from [NOAA's open archive on AWS](https://registry.opendata.aws/noaa-gfs-bdp-pds/). Borders and coastlines:
[Natural Earth](https://www.naturalearthdata.com/).

![The flying area: open land, closed airspace, sea, the training launch box and the race launch sites](docs/img/region.png)

## Where it stands

Exploration on the 2025 weather is finished. The final run, with a budget fixed in advance, is scored on the
2026 weather and the race dates. Until it is in, the numbers below are exploration, not results.

![Optimiser and learned pilot at each level of uncertainty](docs/img/dose.png)

- **Flying far alone.** The route optimiser beats the learned pilot when the balloon is predictable. The gap
  closes as the balloon gets less predictable.
- **Racing rivals.** A pilot rewarded for winning wins more than its fair share, by taking more risk.
- **Closed airspaces.** Opening Russia, Belarus and Ukraine adds several hundred kilometres per flight.

```
sh scripts/run_final.sh                              # the final run, from scratch, resumable
.venv/Scripts/python scripts/final_report.py         # its tables
```
