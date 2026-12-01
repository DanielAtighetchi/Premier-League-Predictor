# League-position tests

Use **Start.command → 17** to run the comparison, or **18** to reopen its saved results.

This experiment compares four input sets with both the original logistic regression and neural network:

1. FIFA team ratings only.
2. FIFA team ratings + league positions.
3. FIFA team ratings + main last-3/5/10 form.
4. FIFA team ratings + main form + league positions.

League position adds only each team's competitive rank and a shared missing-position flag: three new inputs. Supporting points, games played, goal difference and alphabetical table display order are excluded. Ranks use the table before the actual match date starts in London. Opening-week ranks stay missing. Missing values use training-only averages, with an indicator to distinguish them from observed ranks.

Training uses 2004–05 through 2023–24 (7,600 matches). Validation is 2024–25 (380 matches); the retrospective test is 2025–26 (380 matches). All candidates retain exactly the same fixtures. Each uses 400 gradient steps, seed 42, the same learning rate and regularization, and the original 12/8-unit neural layers. No 2026–27 example enters the experiment.

The model with the lowest validation log loss is selected before calculating test scores. Test predictions supply all three probabilities: home win, draw and away win. Test accuracy selects the largest probability. Compare the same learner with and without positions to assess the feature addition. Lower log loss is better.

The saved report also shows approximate 95% intervals for each paired test-loss change, resampling calendar weeks. An interval spanning zero leaves the direction uncertain in this season. These intervals condition on the fitted models and do not resolve all uncertainty.

Results are in `Results/League Position Comparison/`:

- `READ_RESULTS.html`: readable report.
- `READ_RESULTS.md`: text report.
- `evaluation.json`: complete metrics, feature names, source/code hashes, split counts and paired intervals.
- `evaluation_models.json`: training-only fitted weights and imputation values.
- `test_predictions.csv`: all eight candidates' home/draw/away probabilities for every test game.
- `comparison.csv`: summary scores.

The original ratings/form control scores reproduce the previous comparison. Original results and betting replays are preserved. The league-position experiment does not refit a deployment model or calculate betting profits.

The 2025–26 season has already been inspected. FIFA rating availability dates remain unverified. These are exploratory retrospective results, rather than proof of future forecasting performance.

From the project folder, run `./Start.command compare-positions`. The run uses saved local data and downloads nothing. Dates remain fixed unless explicitly changed using the Python command's season arguments. Tests can be run with `python3 -m unittest test_positions_compare` from Models/Comparisons using a Python environment with NumPy.
