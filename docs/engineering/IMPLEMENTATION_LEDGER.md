# Campaign integrity implementation ledger

Base revision `3e81bfef6dd224a3855f1fe559eced177d862fc9`. Codex contributed infrastructure, test fixtures, integration and documentation for student review. The students own scientific hypotheses, model implementations and interpretation.

| Priority | Workstream and acceptance | Decision and files | Evidence / status |
|---|---|---|---|
| P0 | A download never asks the provider for observations after development. A corrupt source cannot enter a campaign. | Bound acquisition in data/download and data/pipeline. Validate provenance and daily OHLCV in experiments/sources. | Development source and pipeline regressions. |
| P0 | One prospective evaluation per installation, bound to the original experiment and an explicit session calendar. | Project-wide exclusive consumption record and separate protected input tree in experiments/holdout. | Fixture tests only. Genuine authorization and a completed future period are external. |
| P1 | Import a version of research data in the cockpit, inspect it and select it for training. | Immutable CSV + provenance publication in experiments/imports, routes_experiments and the Data view. | Concurrent reimport and API integration tests. |

## Development execution protocol

Before scoring, choose the existing positive and negative control recipes, plus the existing feature-family ablation recipe on SPY through 2019-12-31. Use five seeds 0–4, eight epochs, CPU, existing defaults otherwise. The real campaign compares six feature profiles with the same small MLP. Use the existing inner-selection report and historical validation for descriptive comparison. Both periods have been used for development before. No final evaluation or promotion. Raw prices and weights stay local.
