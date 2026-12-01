# Historical aggregate results

These are reported metrics from the original private research project; the experiments have not been independently rerun in this source-only export.

## Rolling-season evaluation

2018–19 through 2025–26, 380 matches per season, 3,040 unique matches. Earlier seasons train the models, the preceding season provides validation, and all test matches are scored. Weights remain fixed through each test season; form and positions update from earlier match dates only.

| Model | Pooled accuracy | Log loss |
| --- | ---: | ---: |
| Ratings only / logistic | 53.2% | 0.9737 |
| Ratings only / neural | 53.8% | 0.9751 |
| Ratings + positions / logistic | 53.5% | 0.9729 |
| Ratings + form / logistic | 54.2% | 0.9725 |
| Ratings + form / neural | 54.1% | 0.9846 |
| Ratings + form + positions / logistic | 54.0% | 0.9742 |
| Form only / logistic (no FIFA) | 51.2% | 1.0173 |
| Form + positions / logistic (no FIFA) | 52.0% | 1.0110 |
| Frequency baseline | 43.9% | 1.0700 |
| Validation-selected original model | 53.6% | 0.9745 |

### Season-by-season accuracy

| Test season | Ratings + form / logistic | Frequency baseline |
| --- | ---: | ---: |
| 2018–19 | 60.3% | 47.6% |
| 2019–20 | 52.4% | 45.3% |
| 2020–21 | 52.9% | 37.9% |
| 2021–22 | 54.7% | 42.9% |
| 2022–23 | 53.9% | 48.4% |
| 2023–24 | 57.9% | 46.1% |
| 2024–25 | 52.1% | 40.8% |
| 2025–26 | 49.7% | 42.6% |

![Accuracy by season](rolling-season-accuracy.svg)

## November 2026 research campaign

293 development model configurations, 3,345 distinct ensemble rules and 31 frozen base candidates. Development: 2016–17 to 2019–20. Evaluation: 2020–21 to 2025–26 (2,280 matches).

| Strategy | Accuracy | Log loss |
| --- | ---: | ---: |
| Original ratings + form control | 53.6% | 0.9819 |
| Frozen primary ensemble | 53.5% | 0.9795 |
| Frequency baseline | 43.1% | 1.0743 |

The frozen ensemble combines an earlier-xG attack/defence model with a monthly-refitted logistic model using ratings, form and prior-season quality; mixture weights are selected using the preceding validation season. It achieved 58.2% on development matches, not 60% on evaluation. The matched evaluation difference was two fewer correct predictions; the approximate season-cluster interval was −1.05 to +0.88 percentage points.

| Sensitivity check | Accuracy | Log loss |
| --- | ---: | ---: |
| Zero-day xG lag | 53.5% | 0.9795 |
| One-day xG lag | 53.3% | 0.9795 |
| Seven-day xG lag | 53.5% | 0.9794 |
| FIFA removed from monthly component | 52.6% | 0.9883 |

## Interpretation

The additional model search did not improve accuracy compared with the matched original control. A small log-loss improvement is descriptive, not proof of an enduring advantage. Rating snapshot dates and archived xG availability are unverified. These retrospective seasons were previously inspected, and the 60% goal was not met. No prospective performance or betting profitability claim is made. No match-level records, source-derived probabilities or market quote exports are distributed here.
