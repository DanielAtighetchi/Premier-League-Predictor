# Your first Premier League prediction model

This project is designed for your MacBook Air (Apple M4, 16 GB RAM). It trains locally on the CPU. It is deliberately small enough to read and experiment with while learning Python.

**Current status:** the project is prepared, but real match data has not been downloaded and no model has been trained on real Premier League results. Network permission was not granted during setup. Synthetic checks exercise the code only; they do not establish prediction accuracy.

## First run

1. Open this folder in Finder and double-click **run.command**. This opens a small menu in Terminal.
2. Choose **1** to download real match results. This requires internet access and writes files only inside this project.
3. Run it again and choose **2** to train and compare the models.
4. Open **results/READ_RESULTS.md** to see the comparison.
5. Choose **3** for the exact team names, then **4** to predict a match scenario.

The launcher checks for a working Python and NumPy. On this computer the default Python's NumPy has an Intel/Apple Silicon mismatch, so the launcher can use the existing native Python runtime bundled with the desktop app. It does not change or install anything into your system Python. If that runtime is later removed, use the isolated setup below.

Predictions are probabilities of home win, draw and away win after regulation time, including stoppage time. They do not cover extra time or penalties. Entering two teams does not verify that an actual fixture exists.

## The four steps in the code

Read `start.py` in this order:

1. **load_matches** reads completed matches from local JSON files, sorts them by date and excludes results on or after your cutoff day.
2. **make_examples / feature_row** builds a row of numbers for each match using earlier results. Features include the difference in Elo strength, each team's recent goals and points, and how much recent history is available.
3. **fit_model** learns how those numbers relate to outcomes. Training means repeatedly adjusting weights to reduce incorrect probability estimates.
4. **probabilities / predict** uses learned weights and the latest recorded team histories to produce three probabilities that sum to 100% before rounding.

There are three models:

| Model | What it learns | Why it is included |
|---|---|---|
| frequency | Overall home/draw/away rates | A minimum benchmark |
| logistic | A weight for each standardized input and outcome | An understandable first ML model |
| neural | Two hidden layers of 12 and 8 neurons | A small deep-learning experiment |

The neural network uses NumPy directly, so you can see the training calculation without installing a larger framework. It uses tanh activations, a softmax output, cross-entropy training, weight regularization and a fixed random seed. Larger networks and GPU training are unnecessary for this first dataset.

## How testing works

With a cutoff in November 2026, the default split is:

- **Training:** 2015–16 through 2023–24.
- **Validation:** 2024–25; choose the model with the lowest log loss here.
- **Test:** 2025–26; report its performance only after the choice is made.

These seasons advance with the calendar. Both validation and test require 380 completed matches each. Missing or partial seasons cause a clear error instead of silently producing a misleading comparison.

Every match on a date gets its inputs before any result from that date is added. Team histories and Elo update as test results become available, while the tested model's learned weights remain frozen. Standardization is fitted on training data only. Current-season games are excluded from this historical evaluation.

After evaluation, the selected model type is fitted again on **all available completed matches**, including the current season, for future scenarios. That refitted model is separate from the one evaluated on the test season.

**Log loss:** lower is better; it penalizes confident wrong predictions. **Accuracy:** the fraction for which the highest-probability outcome happened. **Multiclass Brier score:** another probability error measure, saved in `evaluation.json` (sum across all three outcomes, without dividing by three). Probabilities have not been calibrated separately. One test season is an initial check, not reliable evidence of an enduring advantage.

## Commands, when you want to learn Terminal

Open Terminal, type `cd ` with a trailing space, drag this folder into Terminal and press Return. Then:

```sh
./run.command download
./run.command train
./run.command teams
./run.command predict --home "Arsenal FC" --away "Liverpool FC" --date 2026-11-21
```

The final line is a **hypothetical scenario**, not a claim about the fixture schedule. Refresh and retrain before current predictions. A future date does not simulate intervening fixtures; the model always uses the state at the latest loaded result. A date before the training cutoff is rejected.

To reproduce a historical cutoff after downloading the data:

```sh
./run.command train --as-of 2026-07-01
```

This includes results strictly before July 1, 2026. It cannot reconstruct when historical corrections first appeared in the source.

## A separate Python environment, when you are ready

You can keep this project's packages isolated from other projects:

```sh
python3 -m venv .venv
.venv/bin/python3 -m pip install -r requirements.txt
./run.command train
```

The package-installation step needs internet access. A fresh virtual environment normally avoids the existing system NumPy mismatch; if it persists, check that your Python and installed packages both target Apple Silicon. The launcher prefers this `.venv` when it works.

## What to learn first

Try one experiment at a time:

1. Find the Python list named `OUTCOMES`. Lists hold ordered items.
2. Find the dictionaries representing each team. Dictionaries store values under names such as `elo`.
3. Follow the `for` loop in `make_examples`. Loops repeat an operation for every match.
4. Change the recent-history window from 5 matches to 10 in **both places** that cap or slice `recent`. Train again and compare validation log loss. Keep notes on the change.
5. Once the pipeline makes sense, add more rolling history or move the neural-network implementation to PyTorch.

After you repeatedly use a validation season to improve the code, reserve a new untouched period for final evaluation. Do not keep tuning to the displayed test results.

## Data and limitations

Source: [OpenFootball football.json](https://github.com/openfootball/football.json), released under [CC0](https://github.com/openfootball/football.json/blob/master/LICENSE.md). The downloader requests Premier League season files from 2015–16 to the current season. Each saved file has a companion source record containing its URL, download timestamp and SHA-256 hash. Source availability and freshness can vary; inspect the latest recorded result printed after training.

The model only uses Premier League results. It lacks injuries, expected goals, lineups, player quality, transfer information and cup matches. Elo ratings persist between seasons, including during relegation; returning clubs can have stale ratings. New clubs start at an average rating. Recent histories also persist across season breaks. These are simplifications to improve later.

If downloading fails, previously downloaded files remain available. Rerun the download to refresh the full set; source metadata is updated with each successful file. No data or results are uploaded, and prediction/training do not make network requests.
