# Premier League Advanced

A CPU-based extension of the separate [Starter model](../Starter/README.md), adding temporal features and input-availability validation. The original research used real match files; the public checkout includes code and synthetic tests but no raw results or fitted model.

**Historical status:** the available-data model was trained in the original research project. Starting-XI rating matchups and weather are implemented as additional features but are **not trained or active yet**, because your historical dataset does not contain those inputs. No missing player ratings or weather have been invented. The full model refuses to train until sufficient historical context is present.

## Open the results first

The original comparison (2024–25 validation and 2025–26 test) produced the following aggregate results:

| Model | Validation log loss | Test log loss | Test accuracy |
|---|---:|---:|---:|
| Frequency baseline | 1.081 | 1.084 | 42.6% |
| Original logistic | 0.996 | 1.032 | 47.1% |
| Advanced logistic | 1.003 | 1.050 | 47.6% |
| Advanced neural | 1.002 | 1.059 | 48.4% |

The new neural model was selected from the two new models using validation log loss. It picked more winners on the test season, but its probabilities scored worse than the original logistic model's. **Adding features has not established a better probability model.** The original remains the stronger reference on log loss.

Because we already examined the original test results, this is a retrospective comparison. It is not a new untouched test. Predictions recorded before future kickoffs are the next independent test.

The original local data snapshot stopped on September 20, 2026. No match data is bundled here; fetch permitted inputs and retrain before attempting predictions. A successful download does not guarantee that the upstream repository itself is current.

## Use the menu

Double-click **run.command**:

1. Train and compare the available-data model.
2. Predict a hypothetical match using that model.
3. List exact team names.
4. Check coverage of the requested inputs.
5. Attempt full-model training; currently this explains what is missing instead of making a fake full model.
6. Refresh Premier League result files from the free source. Internet required. Then choose 1 to retrain and check the printed latest result.

For a fresh clone, download data (option 6) and train (option 1) before prediction. A prediction for a later date uses the latest observed histories; it does not simulate future matches in between.

## Feature representation

| Requested input | Implementation | Current status |
|---|---|---|
| Elo | Separate team ratings and their difference; pre-match updates only; ratings regress 25% toward average between seasons | Active |
| Starting XI and matchups | XI mean/weakest ratings; directional left attack vs opposing right defence, right vs left, centre vs centre; strongest attacker vs weakest assigned defender; missing-channel flags | Implemented; historical inputs missing |
| Home advantage | Model intercept plus historical league home/away points difference and separate home-team home form / away-team away form | Active |
| Last five head-to-head games | Points, goal difference, draw rate and meeting count, oriented to the current home team; meetings older than five years excluded | Active, Premier League only |
| Weather | Temperature, rain, wind and humidity from a pre-match forecast, plus wind/strength and rain/form interactions | Implemented; historical forecasts missing |
| Last five / last ten form | A fixed blend: 75% from games 1–5, 25% from games 6–10; points, goals for and goals against | Active |
| Rest/fatigue | Days since last recorded club game; fixture counts in previous 7/14/28 calendar days; known-history flags | Active as a Premier League fixture proxy |

The form windows are non-overlapping so recent games are not counted twice. Each five-game component has two average-game pseudo-observations to stabilize short histories. Form excludes matches more than one year old. Ten-game venue form uses the last ten games **at that venue type** within the year; these need not be the same ten as overall form.

Home advantage is learned through the prediction weights and home-oriented inputs. Elo updates themselves use a fixed 60-point home adjustment, matching the original model. Games between these teams in cup competitions are not included in head-to-head statistics.

Rest is capped at 30 days, with a separate flag for whether a prior club match is known. Fixture counts are congestion proxies; they do not measure a player's minutes, travel, sleep, injuries or international workload.

To include club cup/European games in congestion, add completed matches to `data/additional_matches.json`. Each entry is a team appearance:

```json
[
  {
    "team": "EXACT TEAM NAME",
    "date": "YYYY-MM-DD",
    "competition": "COMPETITION NAME",
    "source": "SOURCE URL OR DATASET REFERENCE"
  }
]
```

Use real completed matches only, with dates on the London calendar. Do not enter invented dates. PL appearances and additional records are deduplicated by team/date. Same-day earlier matches are conservatively excluded. Current code does not model a club playing twice on one day. Retrain after editing this file.

## Starting-XI matchup details

All 22 starting players must have a stable ID, assigned position and a comparable 0–100 rating available **before the match**. A rating is an input measuring prior player strength; it must not be the performance rating the player earned in the match being predicted, or a season average calculated using later matches.

The channel mappings include:

- Left attack: LW, LM, LAM and LWB; opposing right defence: RB, RWB and RCB.
- Right attack: RW, RM, RAM and RWB; opposing left defence: LB, LWB and LCB.
- Central attack: ST, CF, LST, RST and AM; opposing central defence: CB, LCB, RCB, DM, LDM and RDM.

For each channel, the code compares average ratings and also the strongest assigned attacker with the weakest assigned defender. For example, a 90-rated LW against a 60-rated RB generates a potential 30-point mismatch, subject to any other defenders assigned to that channel. This emphasizes large mismatches in the input representation. The trained model decides how predictive those differences are; no arbitrary probability boost is added.

These are **positional approximations**, not a claim that two players will directly mark each other throughout a match. Players can change sides, formations overlap and centre-backs can provide cover. Missing channels have a zero duel contribution plus a separate presence flag. No player is silently assigned to an invented position.

## Add historical XI and weather context

See **DATA_REQUIREMENTS.md** and `data/fixture_template.json`. The template is deliberately incomplete and will fail validation until real data is entered.

The enriched model uses a fixed prediction cutoff **15 minutes before kickoff**, allowing confirmed lineups to be available. It is a later prediction than the day-level core model. Both lineups and weather must have actually been available by that cutoff; earlier ratings must be dated too. Source timestamps are checked structurally, but you must verify their truth from the source.

Add historical match objects to `data/context.json` and run:

```sh
./run.command status
./run.command train --profile weather
./run.command train --profile full
```

`weather` uses core + forecast features. `full` adds starting-XI matchups as well. Neither profile currently has historical inputs. Full training is tested on synthetic fixtures in the automated checks, but **no real-world full-model accuracy has been measured**.

Training requires at least 760 eligible training matches, 100 validation matches and 100 test matches. Comparators use the same eligible matches. The report shows eligible/total counts, because missing context can select an unrepresentative subset. Coverage thresholds are guardrails, not proof that a sample is large or representative enough.

To validate a single real fixture and later predict with a trained full model:

```sh
./run.command validate-context --profile full --fixture path/to/fixture.json
./run.command predict --profile full --fixture path/to/fixture.json
```

You cannot activate an untrained weather/XI feature just by entering it for one upcoming match. It needs historical training examples first. Live full predictions are rejected if their 15-minute cutoff has not yet arrived.

## Files and code entry points

- `features.py`: the additional inputs and the pre-match time checks.
- `advanced.py`: data coverage, training, comparison and prediction commands.
- `learning.py`: the original small NumPy logistic/neural learner, reused for fair comparison.
- `test_advanced.py`: offline tests using clearly synthetic fixtures.
The following outputs are generated when training locally; they are not included in this checkout:

- `results/core/evaluation.json`: full scores, feature names and SHA-256 input manifest.
- `results/core/test_predictions.json`: held-out match probabilities in home/draw/away order.
- `results/core/model.json`: new model refitted on all eligible completed matches for future scenarios.

First read `CORE_NAMES` in `features.py`, then `blended`, then `core_features`. A feature is one number describing a match before it happens. The model learns how combinations of those numbers relate to outcomes.

The two new candidate models are logistic regression and the same small neural architecture (12 and 8 hidden neurons) as the first project. Both use standardization learned on training data only, 400 gradient steps by default, regularization and random seed 42. The model is selected using validation log loss before test scores are calculated. Historical test inputs update with earlier results but tested model weights remain frozen.

## Isolated Python setup and offline tests

From `Models/Advanced`:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_advanced
```

To run a real-data experiment, use `python advanced.py download` followed by `python advanced.py train --profile core`. Only the package install and the explicit download command need network access. Training, testing and prediction are local. The first project data is from [OpenFootball](https://github.com/openfootball/football.json), under [CC0](https://github.com/openfootball/football.json/blob/master/LICENSE.md). The downloader records per-season source metadata.
