# Compare ratings and form

This guide documents the original ratings/form comparisons. The public checkout contains the experiment code, but not the external datasets, fitted models, or original launcher. See [aggregate results](../../Results/README.md) and [data provenance](../../DATA_SOURCES.md). The three original feature sets were:

1. FIFA team ratings only.
2. FIFA team ratings + the main form workbook's data.
3. FIFA team ratings + the preseason backup's data.

Each experiment trains logistic regression and the neural network, so the report
has six candidate rows, plus a frequency baseline. Compare rows using the same
learner to judge the change in inputs. Lower log loss is better.

Training uses 2004–05 through 2023–24. Validation is 2024–25; test is 2025–26.
The same 7,600 / 380 / 380 fixtures are used for every input set. Default training
is 400 gradient steps, seed 42, with the same regularization and learner code.
Training-column standardization and imputation are fitted without validation
or test results. Validation log loss selects among the six candidates before
test scores are calculated. Nothing refits on the test season in this workflow.

The ratings inputs are home and away overall, attack, midfield and defence.
Each form window adds point share, goals for/against per game, the fraction of
the window available, and a missing-data flag, separately for each team.
There are no other legacy Elo, rest, head-to-head, lineup or weather features.
Form weighting is learned; no fixed 75/25 blend is applied.

The main form has 3/5/10 windows and blank form for each team's first three
league games. The saved backup has 5/10 windows with recorded preseason games.
Thus this compares two feature inputs; it does not isolate preseason from the
different window choices. Neither source file is modified by training.

All fixtures are retained. Missing form values receive an internal training-set
column mean plus a missing-data flag. This is an input-processing choice, not a
new recorded result: source worksheet cells remain blank. Genuine 0% form stays 0%.
Partial windows include their actual games-used fraction as an input.

**This is an exploratory historical comparison.** Exact FIFA archive snapshot
dates are unverified; ratings may include changes from after the match being
predicted. The previous 2025–26 test scores have already been viewed. These
scores are not evidence of leakage-safe future prediction performance.

Files generated in **Results/Comparisons/** during a full local run (not bundled):

- `READ_RESULTS.html`: readable browser report.
- `READ_RESULTS.md`: the same methods and comparison in text.
- `comparison.csv`: numeric score table.
- `evaluation.json`: full metrics, input hashes, feature names and missingness.
- `evaluation_models.json`: training-only fitted weights and preprocessing.
- `test_predictions.csv`: probabilities for the same 380 test matches.

After restoring the original permitted inputs in the paths required by the code, install NumPy and run from `Models/Comparisons`:

```sh
python compare.py
```

To change the number of gradient steps or seasons explicitly:

```sh
python compare.py --epochs 400 --validation-season 2024-25 --test-season 2025-26
```

These commands require the saved JSON snapshots; they do not download or refresh match data. Edits made only inside Excel are not read by this experiment. The required JSON inputs must be restored separately.

## New xG and bookmaker benchmark tests

See [XG_TESTS.md](XG_TESTS.md) for the original shared-history xG experiment, input requirements, train/validation/test seasons, odds timing, uncertainty estimates and limitations. The entry script is `xg_compare.py`; full evaluation requires external source snapshots.
