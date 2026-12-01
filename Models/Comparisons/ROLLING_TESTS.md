# Tests across multiple seasons

Choose **19** in Start.command to run this experiment, or **20** to reopen the saved report.

The default run tests all 380 matches in each of eight complete seasons, **2018–19 through 2025–26**. Training expands from 2004–05. Each test uses the preceding season for validation and only older seasons for training. For example:

| Test | Training | Validation |
|---|---|---|
| 2018–19 | 2004–05 through 2016–17 | 2017–18 |
| 2025–26 | 2004–05 through 2023–24 | 2024–25 |

The original eight candidates use ratings, ratings + positions, ratings + main form, or ratings + main form + positions, with logistic regression and the existing neural network. Four additional controls use form only or form + positions, with both learners and no FIFA rating values.

All learners retain 400 gradient steps, seed 42, learning rate 0.04 and L2 coefficient 0.003. There is no model tuning in this experiment. Missing-value averages and standardization are fitted separately using only each fold's training matches. The earlier form and position rules remain unchanged.

Two model-selection policies are recorded. One chooses among the original eight candidates using validation log loss. The other chooses among the four no-FIFA controls using validation log loss. Each choice is made before scoring its test season. The frequency baseline is a separate reference. Every fixed candidate and both selection policies predict home win, draw and away win for every game.

The source's FIFA snapshot dates remain unverified. The audit checks all relevant saved metadata and records two live archive-page spot checks plus an example of game-release timing versus season-start timing. It does not manufacture publication dates or revise the rating dataset. The no-FIFA controls avoid this specific input-timing issue.

Results are in **Results/Rolling Season Comparison/**:

- `READ_RESULTS.html` and `READ_RESULTS.md`: readable results, per-season table, feature comparisons and audit findings.
- `evaluation.json`: every fold, metric, selection, feature list and input/code hash.
- `model_summary.csv`: full-precision pooled model metrics.
- `season_results.csv`: full-precision metrics for each season and model/policy.
- `test_predictions.csv`: 3,040 test matches, with all model/policy probabilities and model choices.
- `rating_availability_audit.json`: metadata counts, source URLs, research date and limitations.
- `folds/`: training-only fitted models, imputation averages and selections for every test season.

The same match is scored once per model across the pooled tests. Later folds may train on an earlier fold's test season after it has occurred. A fold never trains on its own validation or test season. The 2026–27 season is excluded.

These are retrospective simulations with an already-developed pipeline and archived data. They are not eight newly untouched prospective tests. In particular, 2025–26 has already been inspected. A higher pooled score than that single season does not mean the model itself was improved. Original reports, datasets, fitted models and betting replays are preserved.

From the project folder, run `./Start.command compare-rolling`. Training is local and downloads no new data. The online rating checks are dated research retained in the script and audit, not repeated on every training run.

To run the verification checks, use a NumPy-capable Python from Models/Comparisons: `python3 -m unittest test_rolling_compare`.
