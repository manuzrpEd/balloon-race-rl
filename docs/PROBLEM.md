# Problem statement

## The project in one paragraph

Train reinforcement-learning pilots for the Gordon Bennett gas balloon race, on real archived winds and real
archived forecasts, and use them to answer questions about risk and rules. A gas balloon cannot steer. It
climbs by dropping sand and descends by releasing gas, both run out, and the wind blows a different way at
each height. The winner is whoever lands furthest from the launch site, on dry land, without entering closed
airspace.

## Why this project

We wanted a solo RL project that meets four criteria:

1. RL is the core method, not decoration.
2. It is new, at least in the question asked. Checked, not assumed (see [LITERATURE.md](LITERATURE.md)).
3. It is meaningful: it answers "what happens if the rules or incentives change".
4. It shows recognisable behaviour that is fun to show.

It also has to be buildable alone: a world whose rules are given rather than invented, prior art checked
first, an early kill test, laptop-sized compute, and behaviour reachable through the action space.

## What is given and what is assumed

| Ingredient | Status | Source |
|---|---|---|
| True wind, 13 levels from the ground to about 5,500 m | Real | NOAA GFS analyses, open archive |
| Forecasts the pilot sees | Real | NOAA GFS forecast runs, twice a day, as issued |
| Coastlines and country borders | Real | Natural Earth (public domain) |
| Terrain height | Real, coarse | GFS model terrain, 0.25 degrees |
| Race objective | Real | Furthest landing from launch; dry land only |
| Closed airspace | Real for 2021, assumed for other years | Russia, Belarus, Ukraine, Malta, Iceland (press report of the 2021 rules) |
| Balloon size and ballast | Real, approximate | 1,000 m3 hydrogen; 450 to 750 kg ballast (official race site) |
| Vertical physics | Assumed, from first principles | Buoyancy, drag, venting when full, day and night gas temperature |
| Day and night gas temperature | Assumed | No source read; chosen to give a plausible sunset cost |
| Pilot hand skills (holding a height) | Assumed | A fixed rule that spends as little sand and gas as it can |

The weak points are the last three rows. They are parameters, so each result is re-run with them varied.

## Questions

1. **Does learning earn its place?** With real, wrong forecasts, does a learned pilot land further, or end in
   the sea or in closed airspace less often, than a route optimiser that re-plans on each new forecast?
2. **Does rank change behaviour?** In a field of rivals where only winning counts, does a pilot who is behind
   take more risk than one who is ahead? A team still in the air knows the distance it must beat.
3. **What do closed airspaces cost?** How do winning distances, routes and failure rates change when
   Russia, Belarus and Ukraine are open, or when more airspace closes?

## Kill tests, in order

- **K1 (physics sanity).** A balloon held at a fixed height flies for two to four days on its ballast, and
  the best simple strategies land 1,000 to 2,500 km away on past race dates. Real winners flew 1,145 to
  2,111 km in 36 to 85 hours. If the simulator is far outside this, fix it before anything else.
- **K2 (learning against the optimiser).** On held-out weather, the learned pilot beats the re-planning
  optimiser in mean distance or in failure rate, with a confidence interval that excludes zero. If it does
  not, RL is decoration for question 1 and the project rests on questions 2 and 3.
- **K3 (rivals).** With a win-only objective, the learned pilot's choices depend on its standing in a way
  that changes outcomes. If they do not, there is no rival behaviour to show.

The project stops if K2 and K3 both fail.

## Evaluation protocol

- Weather is split by year: 2021 to 2024 for training, 2025 for choosing settings, 2026 for the final test.
- The five real race dates in the archive (2021, 2022, 2024, 2025, 2026) are never trained on.
- Every method flies the same launches. Differences are reported per launch with a bootstrap interval.
- A method is chosen on the 2025 windows only. The 2026 and race windows are scored once.
- The only real-flight benchmark is the published winner's distance and duration per year. Live tracker
  data is off limits (it would be scraping).
- The reported results come from one run with a budget and tests fixed in advance, listed in
  [METHODS.md](METHODS.md) under "The final run".

## Our constraints

- Everything is done independently. Never contact, or suggest contacting, any person or organisation.
- No scraped data. Only published statistics and openly licensed data, with the licence checked first.
- The repository and the flight viewer are public since 2026-12-29. Nothing else is published until we decide to.
- Windows 11 laptop, 4 physical cores, no GPU. Runs of hours to overnight are fine.
