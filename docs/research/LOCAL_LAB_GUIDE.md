# Run one reproducible development campaign

On Windows from the repository root, run `.\start.ps1`. The launcher installs the project environment and starts the backend and cockpit. For a manual POSIX setup with Python 3.12 and Node 20 or newer, from the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
cd backend
python -m pip install -c requirements.lock -e '.[dev,data]'
python -m alembic upgrade head
python -m uvicorn src.main:app --port 8000
```

In another terminal run `cd frontend`, `npm ci`, and `npm run dev`. Open http://localhost:3000. Use the same backend data directory throughout. Optional PyTorch enables the reference Transformer. The NumPy workflow runs on CPU.

1. In Data, inspect source coverage and provenance or import daily CSV with date, open, high, low, close, volume and adjusted_close. Supply a symbol and origin. Read the quality result and record the permanent source ID. To acquire the course-approved real dataset, run `python -m src.data.download --ticker SPY` from backend. Requests stop at the development cutoff. Each successful download retains a separate directory under `data/raw/yfinance-versions/`.
2. In Training, choose a recipe, datasets, targets, feature families, training profile, explicit paired seed values and compute budget. Estimate and queue. Monitor epochs, elapsed time and failures. Cancel and subsequently resume from the monitor. An interrupted NumPy run resumes from the saved epoch. A completed run is reused only after checkpoint verification.
3. In Evaluation, start with inner validation. Historical validation is a recorded development read. Compare the ensemble, each seed and the strongest simple predictor on the same rows. Inspect intervals, calibration, regime slices and the feature-family comparison. A zero-crossing interval leaves superiority unresolved.
4. Select the same campaign and run in Replay. Generate a trace, advance the market clock, and inspect decision, order, fill or rejection, then cash and equity. Use Explainability and the prediction explorer for individual errors, measured sensitivities and the source of each explanation.
5. Export the recorded report as Markdown, JSON or CSV. Export figures from their chart controls. In Overview, reproduce the campaign from its clean revision with the original snapshot and matching dependencies. Use a new campaign identity for changes. Preserve the whole local campaign, raw retrieval, revision and environment when archiving.

From backend, equivalent headless development recipes are:

```bash
python -m src.experiments.campaigns positive --epochs 8
python -m src.experiments.campaigns negative --epochs 8
python -m src.experiments.campaigns features --source SPY --epochs 8
```

Use the printed UUID in the cockpit to review the saved runs. A new download can differ even with the same period. For an exact older provider vintage, create a fresh MRTL_DATA_DIR, copy the matching archived directory (CSV and provenance together) to raw/yfinance under it, and verify its recorded SHA before training. Back up this directory separately from Git. The repository excludes licensed prices and weights.

For workstation limits set MRTL_MAX_WORKERS and MRTL_WORKER_THREADS before launching the server. One worker and one numerical thread are the defaults. Device choices apply to Transformer runs. A GPU speedup depends on the device and workload. Use the fixture-backed tests for protected evaluation procedures. The historical development workflow ends before any prospective lock.

### Reproduce the transfer diagnostic

Use the clean evaluation revision, dependency versions and two per-ticker CSV hashes in [transfer_evidence.json](transfer_evidence.json). Place the original SPY and TLT CSVs in a fresh development data directory under raw/yfinance. Preserve both acquisition manifests. For a combined inventory, create provenance.json with a tickers array containing the two original per-ticker records (the sources array in the linked evidence has this shape). Training verifies each CSV against its own record. In Training choose both symbols, mark only TLT as held out, and use the exact spec recorded in the evidence. Reproduction requires the research profile, the small MLP, returns-only features, binary executable direction, eight epochs, CPU and seeds 0–4. In Evaluation select historical validation once. The freeze and final-score controls play no part in this workflow.
