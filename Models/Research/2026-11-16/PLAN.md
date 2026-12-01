# Two-hour research session

User request: work continuously for two hours, trying different approaches toward accuracy above 60% generally.

Start: 2026-11-17 00:18:49 UTC (2026-11-16 16:18:49 America/Los_Angeles).
Target end: 2026-11-17 02:18:49 UTC (18:18:49 America/Los_Angeles).

Use all matches and all three outcomes. No confidence filtering, draw removal, odds-selected subsets, target results, final-season tables or future-season features. Keep previous results and data intact.

Baseline: existing ratings + main form logistic, eight historical seasons, 54.2434% accuracy. Those rating snapshots have unverified publication dates. Any new rating-based result inherits that issue. No-FIFA controls must stay visible.

Development tests: chronological folds ending in 2016-17 through 2019-20. Screen model families and feature choices there. This supplies some xG history before every development fit. Evaluation: 2020-21 through 2025-26, reported once finalist/configuration rules are fixed. These seasons are NOT globally untouched; earlier sessions inspected them. Explicitly label the entire effort retrospective and record every attempted configuration. No prospective-performance claim.

Primary chronological rule: training ends before the season immediately preceding a target season. That preceding season is validation. Fit imputers/scalers using training only. Select candidates on validation accuracy, with log loss as tie-break. No test labels for fitted parameters or probability adjustments. Additional rolling training rules are separate, documented experiments.

Families: regularized logistic regression; histogram gradient boosting; CatBoost; random/extra trees; results-based Poisson attack/defence models; small neural networks and simple ensembles if justified by validation.

Features: existing FIFA ratings/main form/positions; rating contrasts; recent and venue-specific results; opponent-adjusted results; rest and league workload; past shots, shots-on-target and corners; historical xG. All histories stop before the actual London calendar date. Preserve the user's first-three-games missing-form rule and first-matchweek missing-position rule. Keep unknown xG publication times and league-only fatigue coverage explicit. No substitutions of final-match statistics into their own inputs.

Bookmaker probabilities may be scored as a separate later/unknown-cutoff reference. If market-assisted candidates are tested, label them explicitly and do not present them as independent day-start models. No real bets or transactions.

Deliverables: experiment ledger; per-season and pooled results; frozen configuration/selection rules; all evaluation probabilities; meaningful leakage/replay tests; source/code hashes; reproducible scripts; concise honest report and recommendation. State if 60% is not reached. Report total wall-clock time accurately.
