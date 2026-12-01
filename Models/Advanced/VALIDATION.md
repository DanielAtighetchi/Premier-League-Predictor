# Verification

- All 9 offline unittest checks passed on November 12, 2026.
- The full-profile training, saved-model loading and prediction path was exercised with synthetic fixtures only; this is not evidence of full-model predictive performance.
- Available-data training used real cached Premier League results: 3,420 training matches, 380 validation matches, and 380 test matches. Original baseline/logistic metrics reproduced the first project's reported values.
- The full profile correctly refuses real-data training because zero historical match-context records are present.
- Launcher shell syntax passed; the core prediction path returns three finite probabilities summing to one before rounding.

The tests cover same-day/future-score leakage, form weighting, head-to-head orientation and five-meeting cap, rest and added club fixtures, season rating regression, left/right positional matching, timestamp/forecast/rating guards, missing context, and synthetic full-profile integration.
