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


## Final workstream ledger

All paths below are relative to the repository. The individual commits preserve the original pre-scoring plan above. The [acceptance record](VALIDATION.md) records execution and the [audit](PRODUCT_AUDIT.md) describes remaining scope.

| Priority | Workstream and acceptance | Principal files / decision | Status and dependency |
|---|---|---|---|
| P0 | Fix observation, target, execution and accounting clocks | backend/src/experiments/{contracts,replay}.py and evaluation/stats.py | Integrated, deterministic timing tests, historical SPY replay. Requires raw corporate-action events for an executable cash-dividend ledger. |
| P0 | Validate generalization and selection without future influence | backend/src/datasets/, experiments/runner.py and evaluation/evaluate.py | Sparse, rolling, held-out asset and future mutation tests. Empirical cross-asset generalization remains open. |
| P0 | Protect final evaluation globally with paired predeclared candidates | backend/src/experiments/holdout.py, frontend/app/laboratory/page.tsx | Synthetic protocol exercises only. Prospective data, academic selection and authorization outstanding. |
| P1 | Persistent, comparable candidates and exposure-aware evaluation | backend/src/experiments/registry.py, reporting.py, evaluation/evaluate.py | Verified on saved controls and SPY. No candidate eligible. Independent confirmation is a human decision. |
| P1 | Refuse stale or partially restored work, recover the original protocol | backend/src/experiments/{runner,models,worker}.py, api/routes_experiments.py | Checkpoint and runtime/fingerprint checks, exact NumPy epoch recovery fixture. Transformer recovery remains run-level. |
| P2 | Cancel and resume budgeted inner-data search | backend/src/experiments/{search,spec,estimate,campaigns}.py | Grid, random, finite-pool Bayesian and two-stage halving. Conditional availability enforced by model family. Adaptive search effectiveness across markets unmeasured. |
| P2 | Bound workstation memory and parallel workers | backend/src/experiments/hardware.py, datasets/cache.py, services/artifact_lock.py | CPU slot, cache corruption and resource tests; measured kernels in validation record. Actual Windows/NVIDIA scaling unverified. |
| P3 | Complete import-to-report journey | frontend/app/laboratory/, frontend/components/research/, backend/src/experiments/reporting.py | Browser integration and report format checks. Optional human explanation ratings require participants. |
| P0 | Recheck every acquisition and archive retrieval vintages | backend/src/data/{pipeline,download}.py, backend/learning/mlp/{run_study,export_comparison}.py, backend/tests/test_development_sources.py | Legacy pooling bypass and missing import provenance corrected. Independent originals needed to reconstruct earlier vendor vintages. |
| P0 | Execute the frozen real and synthetic protocols | docs/research/{DEVELOPMENT_RESULTS.md,development_evidence.json} | Forty fits, independent-checkout re-scoring and one broker comparison. No final evaluation. |
| P0 | Exercise unseen-asset validation against actual data | docs/research/{TRANSFER_PROTOCOL.md,transfer_evidence.json} | Predeclared in commit 7c4597f before TLT acquisition. Five additional fits, 626 unseen TLT dates, zero eligible cohorts. |
| P0 | Reject daily-bar inputs that would silently change during serialization | backend/src/data/pipeline.py, backend/tests/test_data_pipeline.py | Fractional/negative or overflowing volumes and intraday timestamps are refused before casting. 44 ingestion and source tests passed. |
