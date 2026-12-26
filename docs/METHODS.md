# Methods

How the race is simulated, how the two kinds of pilot work, and how we compare them. The goal and the
questions are in [PROBLEM.md](PROBLEM.md). Every choice and every number is dated in
[DECISIONS.md](DECISIONS.md).

## The race in the simulator

A balloon launches in the evening, flies for up to four days, and its result is the distance from the launch
site to the landing point. A flight that ends in the sea, in closed airspace, in a crash, outside the map or
out of time scores zero.

- **Winds.** NOAA's Global Forecast System, on a 1° grid, over Europe and its surroundings (30 to 72° N,
  30° W to 60° E). The balloon is moved by the analysed wind (what the wind turned out to be). Pilots only
  see the forecasts that had been issued by that hour.
- **Balloon.** A 1,000 m³ hydrogen balloon with sand ballast. It warms in the sun and rises, cools at night
  and sinks, and leaks slowly. Going up costs gas, staying up costs sand. When the sand is gone the flight is
  over. The physics advances in steps of 30 seconds.
- **Decisions.** Every 30 minutes the pilot picks one of 12 actions: hold one of ten heights between 300 and
  5,000 m, float freely, or land.
- **Airspace.** Under the 2021 rule, Russia, Belarus and Ukraine are closed. Two other rule sets open the
  east, or open everything.

The physics constants are assumed from general balloon knowledge, not fitted to real flights. One check ties
them to reality: simple strategies land 1,000 to 2,500 km away after two to four days, as real winners do.

## Weather is split by year

| Use | Weather | Windows of five days |
|---|---|---|
| Training | 2021 to 2024 | 95 |
| Choosing settings | 2025 | 12 |
| Final test | 2026 | 11 |
| Race dates, never trained on | 2021, 2022, 2024, 2025, 2026 | 5 |

Every method flies the same launches: six random sites and evening hours per window, or the real site on a
race date.

## The route optimiser

The optimiser is the classical method, and the benchmark the learned pilot is measured against. In the
usual terms it is **model-predictive control with an evolutionary random search**, scored on a small set of
forecast scenarios. It is not a grid search: a plan has 33 blocks with 11 possible actions each, about
10^34 plans, far too many to try one by one.

1. **Plan.** A plan is one action for each 3-hour block of the next 99 hours, with one block where it lands.
2. **Random start.** It draws 383 random plans and adds the plan kept from the previous round.
3. **Score.** Each plan is flown through the full balloon physics on the latest forecast and scored by the
   race result.
4. **Evolve.** It keeps the best 24 plans, makes 360 new ones by small random changes to them (another
   height for a few blocks, an earlier or later landing), and scores those. This is repeated three times.
5. **Repair.** Along the way a plan's landing is moved to the best point over open land on its own track.
6. **Fly and re-plan.** It flies the first 3 hours of the best plan, then starts again with the new forecast
   and the balloon's real state.

Because the search is random, it finds a good plan, not a proven best one.

**The hedge.** The forecast is wrong, so each plan is scored on five versions of it: as issued, and with the
wind pushed 2 m/s to the north, south, east and west. The plan's score is the average of the five results.
This does not average the errors away. It favours plans that still end well when the wind is somewhat
different from the forecast, for example plans that do not pass close to a coast. The five versions are a
small fixed set, and the size of the push (0, 1, 2 or 3 m/s) was chosen by trying each on the 2025 weather.
That choice is the only grid search in the method.

**Hindsight** is the same search run on the true wind. No real pilot can have it. It marks the ceiling.

## The learned pilot

The learned pilot is a small neural network (two layers of 256 units) trained by trial and error with PPO
(Schulman et al., 2017). It flies 1,024 balloons at once on training weather. It is rewarded for the
kilometres it gains from the launch site and loses them all if the flight ends void. After training it
decides almost instantly, with no search.

What it sees at each decision (148 numbers that carry information, the "short view"):

- its instruments and position: height, climb rate, gas temperature, sand and gas left, sun and time of day,
  hours flown and left, distance from the launch site;
- where the land, sea and closed airspace are in eight directions around it;
- for each of the ten heights, where the forecast wind would carry it over the next 24 hours, and whether
  that ends over open land;
- its last action.

The optimiser and the learned pilot get the same forecast and the same balloon state. Neither sees the true
wind ahead. A longer forecast view (out to 72 hours) was tried and did not help, so it is switched off.

![Learning curve of the solo pilot](img/curve.png)

The pilot learns most of what it will learn in the first 40 million decisions and gains about 60 km more
between 60 and 120 million. The final budget is 120 million decisions, about two to five hours on four
processor cores.

## A balloon that cannot be calculated in advance

A real crew does not know exactly how its balloon will behave. We add three unknowns:

| Unknown | What it does | Size at level 1 (assumed) |
|---|---|---|
| Leak rate | One draw per flight | About 0.3 to 0.8 % of the gas per hour |
| Sun under cloud | Changes the daytime heating, lasts about 6 hours | From 0.55 (overcast) to 1.375 (clear) of normal |
| Rising and sinking air | Pushes the balloon up or down, lasts about 5 minutes | 0.3 m/s by day low over land, 0.1 m/s elsewhere |

These sizes are assumptions. They were set once, before any comparison, by checking that a balloon holding
one height loses a little endurance on average and varies much more from flight to flight. Level 2, 3 and 4
multiply the sizes by 2, 3 and 4. Level 0 is the balloon known exactly.

- Each launch has its own fixed draws, so every method meets the same leak, cloud and air on it.
- The optimiser knows the kind of uncertainty and plans against random draws of it, but not the draws the
  flight will get. Hindsight knows the true draws.
- The learned pilot is trained at the level it will fly and sees only its instruments.

![Optimiser and learned pilot at each level of uncertainty](img/dose.png)

This chart is from exploration runs on the 2025 weather. The optimiser is ahead when the balloon is
predictable. The gap closes as the balloon gets less predictable, by about 65 km per level (95 % interval 28
to 112). The pilot's mean is ahead only at level 4, and that single difference is not clear of zero. Level 4
is also where landing crashes begin, so it is the edge of what the physics model supports.

## Races with rivals

A race has eight balloons from the same site at the same hour. All eight pilots are learned pilots.

- **The field: six seats.** Two solo pilots, trained alone as above and then frozen. They fly for distance
  and ignore the others.
- **The learner: two seats.** A copy of a third solo pilot, trained for 60 million more decisions inside
  races on training weather. It also sees eight numbers about its rivals, among them the best distance already landed, the best still
  in the air, its own gap to the leader and its rank.
- **Rewarded for distance:** the learner earns its own kilometres, as before.
  **Rewarded for winning:** it earns 1 if it lands furthest of the eight and 0 otherwise.

To score a learner, we put one copy of it among seven field pilots on weather it never trained on. With
eight equal pilots it would win one race in eight, 12.5 %.

Race training changes three things at once: more training, a different reward, and the sight of rivals. Four
learners and a control pull them apart:

| | Sees rivals | Rivals hidden |
|---|---|---|
| Rewarded for distance | more training, sight of rivals | more training only |
| Rewarded for winning | more training, win reward, sight of rivals | more training, win reward |

The control is the third solo pilot with no race training at all.

## How methods are compared

- All methods fly the same launches with the same draws. We take the difference launch by launch.
- The 95 % interval comes from resampling whole weather windows 5,000 times, because launches in one window
  share weather.
- A learned method is trained three times with different random seeds. Its result on a launch is the mean of
  the three. The spread between seeds is shown beside it.

## The final run

Every run marked "exploration" in the log was made while we were still choosing. The reported
results come from one command, with the budget fixed before the 2026 weather or the race dates were scored:

```
sh scripts/run_final.sh               # trains and scores everything, resumable
.venv/Scripts/python scripts/final_report.py
```

| Fixed in advance | Value |
|---|---|
| Solo pilot | 120 million decisions, short view, three seeds at each of the levels 0 to 4 |
| Optimiser | 384 plans, hedged 2 m/s, re-planning every 3 hours |
| Rival learners | 60 million race decisions, three seeds in each of the four cells, level 1 |
| Airspace | Optimiser at level 1 under the three rule sets |

The tests, also fixed in advance, all on the 2026 launches:

1. **Learned pilot against optimiser (kill test K2).** At level 1, pilot minus optimiser in mean distance.
   Passed only if the interval is above zero.
2. **Trend.** The change in that difference per level of uncertainty, over levels 0 to 4. This tests whether
   the learned pilot is hurt less by an unpredictable balloon.
3. **Rivals (kill test K3).** Win share of the learner rewarded for winning, minus the control's. Then the
   same with rivals hidden, and the difference between the two.
4. **Airspace.** Distance with the east open, and with everything open, minus the 2021 rule.

The five race dates give one flight each, so they are shown as a table without intervals.
