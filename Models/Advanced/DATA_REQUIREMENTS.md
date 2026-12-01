# Data needed to finish training every requested feature

The current model has **zero** historical starting-XI/weather context records. The working core model excludes those feature groups explicitly. The full model's code and tests exist, but it is not trained on real matches.

## Free data findings

- Existing [OpenFootball](https://github.com/openfootball/football.json) files provide results and dates for the current experiment. They do not provide the required starting-player ratings or weather forecasts.
- [StatsBomb Open Data competition coverage](https://github.com/hudl/open-data/blob/master/data/competitions.json) currently lists Premier League seasons 2003–04 and 2015–16. Those historical lineups are useful for research but do not supply the recent multi-season starting-XI/rating histories needed to extend this 2024–25/2025–26 evaluation. StatsBomb's event and lineup data also does not automatically define a suitable common pre-match player-strength rating.
- [Open-Meteo Single Runs](https://open-meteo.com/en/docs/single-runs-api) can provide forecasts from archived individual runs. Coverage depends on the weather model; the documentation currently lists ECMWF coverage from March 2024 and most other models from April 2026. A run's initialization time is **not** the time it became public: the documentation notes several hours of computation/distribution delay. Preserve actual availability evidence; do not label initialization time as forecast availability.
- [Open-Meteo Historical Forecast](https://open-meteo.com/en/docs/historical-forecast-api) stitches forecasts into a continuous series. That alone does not prove a value was available at the chosen pre-match cutoff. Observed weather/reanalysis is also different from a pre-match forecast.
- [API-Football's lineup documentation](https://www.api-football.com/documentation-v3) describes formation/start-XI/grid fields, but coverage and pre-match availability must be checked by fixture and season. It also exposes match performance ratings, which must never be used as that same match's pre-game player ratings. No API subscription was purchased or connected.

No single verified free source in the existing project currently covers all the required historical XI positions, comparable dated ratings, pre-match forecasts and all-competition workload. A free-data route needs additional collection, identity matching and rating construction. The input format below makes that work possible without pretending it is finished.

## Historical match contract

`data/context.json` is a JSON array, one object per match. `data/fixture_template.json` shows the fields. The date/home/away strings join to the result files exactly. Dates use the London calendar, and all timestamps include a timezone.

Required for weather/full:

- `date`, `home`, `away` and `source`.
- `kickoff_utc`: the actual kickoff timestamp.
- `cutoff_utc`: exactly 15 minutes before kickoff.
- `weather.kind`: `forecast`.
- `weather.available_at`: when the forecast values became available, no later than cutoff.
- `weather.valid_at`: the forecast hour, within one hour of kickoff.
- `weather.source`: the source URL or archived dataset/run reference.
- `weather.temperature_c`, `precipitation_mm` (hourly accumulation), `wind_kph`, `humidity_pct`.
- Optional `weather.run_initialized_at`: retained for auditing; it must not be later than the stated availability.

Additional requirements for full:

- `rating_system`: one consistent rating definition/scaling for both teams and historical seasons.
- `home_lineup` and `away_lineup`: `confirmed: true`, a real `available_at`, and exactly 11 starters, including one GK.
- Every player: stable `player_id`, `name`, supported `role`, a 0–100 `rating`, `rating_available_at`, `rating_source`, and `rating_basis`.
- Allowed rating bases: `prior_matches`, `dated_external_rating`, `manual_pre_match`. Manual ratings must have been recorded before the match; retrospective guesses are not valid historical training data.

Roles supported: GK, LB, LWB, LCB, CB, RCB, RB, RWB, DM, LDM, RDM, CM, LCM, RCM, AM, LAM, RAM, LM, RM, LW, RW, ST, CF, LST, RST. A generic label like MID or DEF is insufficient to assert a left-wing/right-back duel.

All ratings and lineups must have availability timestamps on or before cutoff. No duplicate player may appear across the two starting XIs. Unknown values must remain missing; they must not be assigned a fictional average and described as observed.

These checks cannot establish that a source timestamp is truthful. Keep raw source snapshots and provenance outside the feature file as evidence. Avoid season aggregates or revised historical ratings that incorporate later games.

## Building player ratings later

A defensible free-data extension could learn a positional player-strength rating from prior appearances, using only older observations at every training date. Ratings must be recomputed chronologically; calculating one rating from an entire career and applying it to earlier matches would leak future performance. Players, transfers, positions and team identifiers need stable joins.

There are no fabricated 0–100 ratings in this project. The chosen rating formula would itself need validation before treating a 90-versus-60 comparison as meaningful.

## Workload

`data/additional_matches.json` accepts completed club appearances outside the PL. This expands calendar-based rest and congestion proxies but does not provide individual minutes, substitutions, travel or international-player workload. Real player fatigue would need those additional histories and available-at time checks.
