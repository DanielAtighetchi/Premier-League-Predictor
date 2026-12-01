# Run the xG and bookmaker tests

Use **Premier League Predictor/Start.command → 13** to rerun these tests, or
**14** to open the saved results without retraining. Training is local. It uses
the saved JSON snapshots behind the xG, form, ratings and odds workbooks.

There are six input sets, each tested with logistic regression and the small
neural network:

1. Ratings only.
2. Ratings + main results form.
3. Ratings + preseason results form.
4. Ratings + xG form.
5. Ratings + main results form + xG form.
6. Ratings + preseason results form + xG form.

All use **2014–15 through 2023–24** for training (3,800 matches), **2024–25** for
validation (380) and **2025–26** for testing (380). The three controls are newly
trained on that same shorter history. The older option-9 comparison trains
from 2004 onward and its scores should not be used as the control for xG.

xG means each team's pre-match last-3/5/10 averages for and against, games-used
fraction, and a missing flag. Each team's first three league games have missing
xG. No target-match xG or future result enters a feature. The historical
Understat archive is the only xG source here; the different current-season
provider is excluded.

Numeric missing values use training-only column means; genuine zero xG is
preserved. Standardization also uses training matches only. The models use the
same 400 gradient steps, seed 42 and regularization as the earlier experiment.
All test weights are frozen. Validation selects the learned model before test
metrics are calculated. There is no deployment refit or odds-feature model.

Bookmaker probability benchmarks are calculated separately for Bet365 and
market-average pre-closing/closing series. Their inverse prices are normalized
to sum to one, adjusting proportionally for overround. The quote capture times
are unknown, and closing prices are a later-information reference. These are
not demonstrated executable prices at the model's start-of-day cutoff. No
Pinnacle series is scored due to the source's staleness warning from July 2025.

Results are saved in **Results/XG Comparison/**:

- `READ_RESULTS.html` and `READ_RESULTS.md`: scores, methods and limitations.
- `comparison.csv`: all twelve learned-model score rows.
- `evaluation.json`: full metrics, market benchmarks, matched xG comparisons,
  confusion matrices, missingness and input/code hashes.
- `evaluation_models.json`: training-only fitted weights and preprocessing.
- `test_predictions.csv`: outcome probabilities for all models and benchmarks
  on the same 380 fixtures.
- `calibration.csv`: fixed probability-bin diagnostics for the model selected
  using validation. This does not fit a calibration correction.

The paired xG comparisons report base loss minus xG loss. Positive means xG
helped; negative means it hurt. Approximate 95% intervals resample calendar weeks
2,000 times. They are exploratory estimates conditional on the fitted models
and this one season, not proof of performance in future seasons.

**The source timing limitations remain.** FIFA archive ratings may have changed
after historical kickoffs, and archived xG first-publication timestamps are
unverified. The 2025–26 test has already been examined. Results cannot establish
leakage-safe live performance or betting profitability. This workflow does not
place bets, access accounts, choose a staking rule or simulate profits.

In Terminal, from the project folder:

```sh
./Start.command compare-xg
```

To run coding checks, use a Python environment with NumPy in Models/Comparisons:

```sh
python3 -m unittest -v test_xg_compare
```

The existing Starter, Advanced and option-9 ratings/form results are preserved.
