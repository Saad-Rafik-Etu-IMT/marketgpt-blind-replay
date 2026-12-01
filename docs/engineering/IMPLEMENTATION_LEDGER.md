# Campaign integrity implementation ledger

Base revision `3e81bfef6dd224a3855f1fe559eced177d862fc9`. Codex contributed infrastructure, test fixtures, integration and documentation for student review. The students own scientific hypotheses, model implementations and interpretation.

| Priority | Workstream and acceptance | Decision and files | Evidence / status |
|---|---|---|---|
| P0 | A download never asks the provider for observations after development. A corrupt source cannot enter a campaign. | Bound acquisition in data/download and data/pipeline. Validate provenance and daily OHLCV in experiments/sources. | Development source and pipeline regressions. |
| P0 | One prospective evaluation per installation, bound to the original experiment and an explicit session calendar. | Project-wide exclusive consumption record and separate protected input tree in experiments/holdout. | Fixture tests only. Genuine authorization and a completed future period are external. |
| P1 | Import a version of research data in the cockpit, inspect it and select it for training. | Immutable CSV + provenance publication in experiments/imports, routes_experiments and the Data view. | Concurrent reimport and API integration tests. |

## Development execution protocol

Before scoring, choose the existing positive and negative control recipes, plus the existing feature-family ablation recipe on SPY through 2019-12-31. Use five seeds 0–4, eight epochs, CPU, existing defaults otherwise. The real campaign compares six feature profiles with the same small MLP. Use the existing inner-selection report and historical validation for descriptive comparison. Both periods have been used for development before. No final evaluation or promotion. Raw prices and weights stay local.

| Priority | Workstream and acceptance | Decision and files | Evidence / status |
|---|---|---|---|
| P0 | Real session boundaries govern purging even if features remove decision rows. | Runner joins masks to each asset's full bar calendar. Optional rolling training windows and unseen assets are frozen in the spec. | Sparse-calendar, nested rolling and held-out asset mutation fixtures. |
| P0 | Inner-selection regime bins cannot learn from the selection data. | Fit volatility terciles on inner training. Compute regime slices against each target's actual rows. | Evaluation integration and mutation tests. |
| P0/P2 | Keep correlated dates together, disclose campaign-wide comparisons and bound bootstrap workspace. | Circular prefix sums preserve the sampled dates and truncate the final block. Reporting includes Bonferroni intervals across predeclared candidate, baseline and ablation contrasts. | Fixed-seed parity and measured kernel benchmark. |

| Priority | Workstream and acceptance | Decision and files | Evidence / status |
|---|---|---|---|
| P1 | Recovery skips only verified runs. Concurrent writers preserve audit events. | Checkpoint binding in experiments/models, campaign and ledger locks in runner, unique JSON staging files in study_artifacts. Workers propagate failures via their exit code. | Recovery test corrupts weights, retrains, checks identity and submits 12 concurrent reads. |
| P1 | Reproduce an unchanged campaign without modifying its source. | Reproduction API and Overview button require matching clean revision and locked development inputs. Existing duplicate action remains available for edited configurations. | Exact rerun creates an independent experiment with original spec and split. |
