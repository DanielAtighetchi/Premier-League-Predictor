# Premier League Predictor

**Personal machine learning research project** · Python · Probabilistic classification · Sports analytics

A local research pipeline that estimates the probability of home win, draw and away win in English Premier League matches. It progresses from interpretable NumPy baselines to advanced feature engineering, chronological validation and model/ensemble comparisons.

> **Start here:** [Historical results](Results/README.md) · [Starter model](Models/Starter/README.md) · [Advanced model and offline checks](Models/Advanced/README.md) · [Data provenance](DATA_SOURCES.md)
>
> This public repository contains source code and aggregate historical results, not the original datasets or fitted models.

## Project highlights

- 293 development model configurations and 3,345 distinct ensemble rules explored.
- 8 complete rolling test seasons covering 3,040 matches.
- Chronological training and validation splits, training-only imputation and scaling, monthly refitting and robustness checks.
- Elo, recent form, venue, goal and expected-goal strength, club ratings, league positions and promoted-club priors.
- Logistic regression, MLPs, CatBoost, gradient boosting, extra trees, SVM, KNN, LDA, Poisson goals and Dixon–Coles-style models.

```mermaid
flowchart LR
  A[Historical matches] --> B[Temporal features]
  B --> C[Fit on earlier seasons]
  C --> D[Validate on preceding season]
  D --> E[Evaluate later matches]
  E --> F[Accuracy and log loss]
```

## Selected historical results

| Rolling evaluation, 2018–19 to 2025–26 | Accuracy | Log loss |
| --- | ---: | ---: |
| Ratings + form / logistic | 54.2% | 0.9725 |
| Ratings + form / neural | 54.1% | 0.9846 |
| Ratings-only neural | 53.8% | 0.9751 |
| Frequency baseline | 43.9% | 1.0700 |

In the subsequent frozen evaluation on 2,280 matches from 2020–21 to 2025–26, the selected ensemble achieved **53.5%** accuracy and **0.9795** log loss. The original control achieved **53.6%** and **0.9819** on the same matches. The 60% accuracy target was not achieved; greater model complexity did not reliably improve accuracy.

![Rolling-season accuracy of ratings + form logistic regression compared with a frequency baseline](Results/rolling-season-accuracy.svg)

See [aggregate evaluation results](Results/README.md) for experimental design and limitations.

## Repository layout

| Path | Purpose |
| --- | --- |
| [Models/Starter](Models/Starter) | NumPy frequency, logistic and neural baselines |
| [Models/Advanced](Models/Advanced) | Temporal features, richer input schema and synthetic tests |
| [Models/Comparisons](Models/Comparisons) | Feature ablations and chronological comparisons |
| [Models/Research/2026-11-16](Models/Research/2026-11-16) | Model search, ensemble selection, monthly refit and robustness code |
| [Data](Data) | Source descriptions and data-building tools; no raw tables |
| [Results](Results) | Aggregate historical metrics only |

## Getting started

The starter model uses Python 3 and NumPy:

```sh
cd Models/Starter
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python start.py --help
```

The starter's `python start.py download` command retrieves OpenFootball result files. Then `python start.py train` trains and evaluates the local models. Review the [starter guide](Models/Starter/README.md) and source terms before fetching data. No pre-trained model is included.

For offline synthetic checks, open a fresh terminal at the repository root with NumPy installed (or activate the environment created above):

```sh
cd Models/Advanced
python -m unittest test_advanced
```

Research dependencies are listed separately in [requirements.txt](Models/Research/2026-11-16/requirements.txt). The full historical experiment requires external data, original snapshots, frozen configurations and intermediate run artifacts that are not included in this source-only export. The comparison guides document the original full research setup; archived source files and detailed outputs are not bundled. The independent starter and synthetic advanced checks are the intended entry points for a fresh clone.

## Limitations and data provenance

The historical seasons were previously inspected; these are retrospective experiments, not prospective tests. Club-rating snapshot dates and archived xG/market capture times are not verified. The project does not establish a predictive or financial edge. The full lineup/weather extension has no sufficient historical training inputs. Results are saved aggregate metrics, not newly reproduced in this export.

This export omits raw third-party data, detailed match-level results, fitted models, cached features, research runs and serialized ensemble records. See [data provenance](DATA_SOURCES.md) for source rights and reproduction limitations.

## Author

Daniel Atighetchi — independent personal project.
