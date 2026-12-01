# Model research code

The November 2026 research campaign explored model families, temporal features, training policies and ensembles. See [aggregate results](../../../Results/README.md) and [data provenance](../../../DATA_SOURCES.md).

- `code/research_data.py`: feature data and cutoff handling.
- `code/experiment_runner.py`: model training and evaluation.
- `code/online_runner.py`: monthly-refitting experiments.
- `code/ensemble_search.py`: development ensemble search.
- `code/robustness_checks.py`: sensitivity checks.
- `code/verify_campaign.py`: verification of original full experiment artifacts.

Create a local Python 3.12 environment and install the listed research requirements. Full historical reconstruction needs the original input data, cached features, frozen configuration files and saved runs. These are not included in this publication export. The supplied code illustrates the methodology; archive-dependent commands and verification checks are not expected to succeed on the source-only checkout.
