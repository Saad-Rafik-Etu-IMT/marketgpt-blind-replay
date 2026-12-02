# ADR 001 · Evidence and execution boundaries

**Status** Implemented for local development. Academic review pending.

A dataset path and seed alone proved insufficient for reproduction. Two acquisitions of the same symbol and dates returned different normalized CSV hashes. Campaigns also mix three clocks unless explicit metadata travels with the model: observation at the close, execution at the next open, and later valuation.

1. Keep the existing FastAPI modular monolith and deterministic simulation broker. SQLite holds trading state. Filesystem manifests hold immutable experiment configuration, data hashes, training metadata and results. Write through unique temporary files and use SQLite writer locks for concurrent campaign or ledger writes.
2. Bound acquisition before requesting prices. Validate data again at ingestion. Preserve each retrieval and use its fingerprint in the experiment. Cache causal features by input, implementation revision, feature registry and dependency versions. Fit learned transforms inside each authorized training partition.
3. Keep predictive targets, executable-return labels and broker accounting separate in saved manifests. Compare methods on the same eligible rows, horizon and assets. Economic interpretation belongs to the explicit position policy.
4. Tune on inner data. Use paired market-date block comparisons for development evidence, with separate accounting for families of tests and seeds. Real data at development time cannot establish prospective performance.
5. Freeze a prospective comparison only on explicit authorization. Require identity checks and one exclusive project-wide consumption record. The local filesystem owner controls the trust boundary.
6. Retain the teaching models, reference Transformer and explanation service as separate components. A model explanation must use recorded evidence. AI-assisted integration and test work is attributable to Codex; students review hypotheses, harms, interpretation and academic claims.

Tradeoffs include duplicated bytes for preserved downloads, conservative screening, and reproducibility tied to available data vintages and dependencies. A single-process scheduler with bounded local subprocesses fits the supported workstation topology. Distributed scheduling, real trading and automatic academic confirmation add no acceptance evidence here.
