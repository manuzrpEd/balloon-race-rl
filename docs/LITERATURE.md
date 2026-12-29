# Literature and prior art

Checked on 2026-12-22, with a second pass on 2026-12-29 for the sources the first pass had left out. Each entry says what was read: **full** (page or repository read), **abstract**, or
**summary** (known only through a search summary). Nothing here was found by contacting anyone.

## How the search was done

- GitHub: about 60 repository searches and 10 code searches on balloon terms, with the closest
  repositories opened and read.
- arXiv API: about 30 queries. Empty arXiv results are weak evidence.
- Web: about 20 searches, most of them thorough.
- Second pass, 2026-12-29, on the sources left out of the first:
  - Scholarly indexes. Google Scholar refused automated reading (it redirects to a sign-in step). In its
    place: 3 OpenAlex queries, 1 Semantic Scholar query and 6 scholar-style web searches in English, German
    and French. On the broadest OpenAlex query the first 10 of 59 results were read.
  - SSRN refused automated reading (HTTP 403). In its place: 2 web searches and 1 OpenAlex query on balloon
    races, tournaments and risk taking. SSRN itself was not searched from the inside.
  - Ballooning communities: 5 web searches in three languages and 4 pages read in full (two team blogs, an
    organiser's page, a race tracker page). Reddit was not queried directly.
  - Result: no learning agent, no automated strategy optimiser beyond those listed below, and no economics
    or tournament paper on balloon racing. Two new neighbours, both outside the race: a CNES poster (2025)
    on learned position-holding for stratospheric balloons, seen as a search summary, and the engineering
    note on vertical motion listed under physics.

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
  below 6,000 m, compared with real flights). Not readable: the host's certificate is broken. Seen again on
  2026-12-29 as a search summary: a vertical model fitted with data from a race flight, with no learning and
  no race objective.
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

### The official rules

The FAI site refused automated reading again on 2026-12-29, for the 2024 event rules and for the model rules.
One edition was read in full from an organiser's own site: "Rules for the 54th Coupe Aéronautique Gordon
Bennett", Bristol 2010, approved by the FAI ballooning commission in March 2010, 11 pages, which includes the
general rules of 1980 as amended in 2008 and 2010. So the rules below are from the primary text of 2010, and
their wording for 2021 to 2026 is not confirmed.

| Rule, 2010 edition | Section | In this project |
|---|---|---|
| "The winner shall be the team covering the greatest distance" | 1.3 | Same |
| Distance is the arc of the great circle from launch to landing | 5.1 | Same |
| "Pilots landing on water such as lakes, seas, or rivers will not receive a result" | 7.1 | Same: a sea ending is void. Lakes and rivers are not on our map |
| Envelope of at most 1,000 m3, hydrogen or helium, not pressurised | 3.1 | Same, hydrogen |
| Ballast is water or fine sand only; no mass limit is stated | 3.5 | Sand, 450 to 600 kg at launch |
| Pilots obey each country's aviation rules; no list of closed countries | 6.3 | The closed countries come from a 2021 press report |
| Penalties: from 2 % of the best distance for technical infringements, 5 % for serious ones, and disqualification "as a guide" for intentional airspace violations | 6.4 | Simpler and harsher: entering closed airspace voids the flight |
| No maximum flight duration | | The weather window ends a flight after about four days |
| Each balloon carries the organiser's tracker, and the organisers publish the balloons' altitudes during the flight | 4.1 | Pilots in our races can see where their rivals are |
| Two pilots per balloon, up to three teams per national club | 2.1 | Not modelled |

Known only from search summaries: the 2024 event rules follow model rules dated 14 March 2024, keep the
1,000 m3 limit and the sand-or-water ballast, and carry a penalty guide for prohibited zones; an FAI news
item of 2024 says teams could not cross a border to the east. Not confirmed: today's definition of the
closed countries and the exact penalty for entering them, whether a rule covers the use of rivals' live
positions, and the text of the FAI Sporting Code, Section 1.

## What is new in this project

- A manned gas balloon at low altitude with sand and gas that run out.
- The race objective with dry-land landing and closed airspace.
- Rivals who compete, and a win-only objective.
- Counterfactuals: rule-change questions such as opening closed airspace.

Maximising distance and ballast-limited control each exist separately in the work above. The project is new
in its question and setting, not in its mechanics.

## Data licences

| Data | Licence | Checked |
|---|---|---|
| NOAA GFS on AWS (`noaa-gfs-bdp-pds`) | Open data, no restrictions on use; attribution asked, no endorsement implied | AWS registry page for the sibling GEFS dataset, via summary; the GFS page itself not read |
| Natural Earth | Public domain | Stated on its site; not re-read today |
| Wikipedia results table | CC BY-SA 4.0 | Standard |
