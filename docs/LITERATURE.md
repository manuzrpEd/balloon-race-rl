# Literature and prior art

Checked on 2026-12-22. Each entry says what was read: **full** (page or repository read), **abstract**, or
**summary** (known only through a search summary). Nothing here was found by contacting anyone.

## How the search was done

- GitHub: about 60 repository searches and 10 code searches on balloon terms, with the closest
  repositories opened and read.
- arXiv API: about 30 queries. Empty arXiv results are weak evidence.
- Web: about 20 searches, most of them thorough.
- Not searched: ballooning forums, Google Scholar, SSRN.

## Balloon control with reinforcement learning

| Work | Task | Wind | Rivals | Read |
|---|---|---|---|---|
| Bellemare et al. (2020), Nature, Loon | Hold position, stratospheric superpressure balloon | Real flights | No | From memory |
| Greaves et al. (2021), Balloon Learning Environment, `google/balloon-learning-environment` | Hold position | Generated from reanalysis | No | Repository listing |
| Saunders et al. (2023), arXiv 2303.01173 | Hold position with venting and ballast | Simulated | No | Abstract |
| Jeger et al. (2023/2024), IEEE Robotics and Automation Magazine, DOI 10.1109/MRA.2023.3271203 | Reach a target, small balloon, about 10 km | Real outdoor flights | No | Abstract |
| He et al. (2025), Electronics 14(1) 204 | Reach a target zone | Generated from ERA5 | No | Full (via summary of page) |
| Schuler et al. (2025), arXiv 2502.05014 | Hold position, solar balloon | Forecast data | No | Abstract |
| Haroon and Schuler (2025), arXiv 2510.03823 | Area coverage, cooperating fleet | Simulated | Cooperative | Abstract |
| First-order MPC (2025), arXiv 2511.07761 | Hold position, optimiser beats Google's RL by up to 24% | BLE | No | Summary |
| `ShauryaSen/balloon-gym` (2026, no licence, paper in draft) | Hold position; fleet coverage; targeted observation. On hold: reach a goal, **maximum distance**, waypoints | Real ERA5 with a wrong forecast | Cooperative | Full |

`balloon-gym` is the closest neighbour. Its shelved `max_distance` task trains PPO to get as far from launch
as possible with a stratospheric balloon. It has no licence, so none of its code is used here. Its own
results: learned control beats the planner narrowly at holding position, loses on fleet tasks, and wins
clearly only at the largest forecast error.

## The race itself

| Work | What it is | Read |
|---|---|---|
| Baumann and Stohl (1997), J. Applied Meteorology 36(6) | Trajectory model checked against 1995 race tracks | Summary |
| Fribourg project (2019), frisam.ch | "Trajectory prediction and optimization of the ballast" for the 2019 race | Not readable (site down) |
| NETBAT, ETH Zurich and University of Bern (2026) | Route optimiser on open ensemble forecasts; advised the 2026 winners | News article, full |
| "Aerostat" dashboard (2026) | Displays fleet data and winds; no simulation of altitude choices | Full |
| `bwicki/gb26debrief` (2026) | A team's debriefing website | Full |

None of these is a learning agent, and none models rivals.

## Gas balloon physics

- "Modeling the Vertical Motion of a Zero Pressure Gas Balloon" (Engineering Notes; manned hydrogen balloon
  below 6,000 m, compared with real flights). Not readable: the host's certificate is broken.
- NASA BalloonAscent report (2005) and a NASA zero-pressure model (1983). The copy fetched is a scan with no
  text layer.

So the vertical model in this project is built from first principles, not copied from a validated source.

## Race facts used

| Fact | Value | Source | Read |
|---|---|---|---|
| Objective | Furthest distance from launch | FAI history page; Wikipedia | Summary; full |
| Landing | Dry land only | balloonfiesta.com; Notes from Poland (2021) | Full; summary |
| Closed airspace, 2021 | Russia, Belarus, Ukraine, Malta, Iceland | Notes from Poland (2021) | Summary |
| Ballast at launch | 450 to 750 kg; FAI says 500 kg | legends.gordonbennett.aero; FAI Q&A | Summary |
| Envelope volume | 1,000 m3, hydrogen | Secondary sources | Summary |
| Winners 2017 to 2026 | 1,145 to 2,661 km, 36 to 86 h | Wikipedia results table (CC BY-SA) | Summary, not checked line by line |

The official rulebook (FAI) refused automated reading, so no rule here comes from the primary source.

## What is new in this project

- A manned gas balloon at low altitude with sand and gas that run out.
- The race objective with dry-land landing and closed airspace.
- Rivals who compete, and a win-only objective.
- Rule-change questions (airspace).

Maximising distance and ballast-limited control each exist separately in the work above. The project is new
in its question and setting, not in its mechanics.

## Data licences

| Data | Licence | Checked |
|---|---|---|
| NOAA GFS on AWS (`noaa-gfs-bdp-pds`) | Open data, no restrictions on use; attribution asked, no endorsement implied | AWS registry page for the sibling GEFS dataset, via summary; the GFS page itself not read |
| Natural Earth | Public domain | Stated on its site; not re-read today |
| Wikipedia results table | CC BY-SA 4.0 | Standard |
