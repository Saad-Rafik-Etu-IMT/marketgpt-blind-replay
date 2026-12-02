# Verification record · scientific hardening

## Executed gates

| Gate | Result | Scope |
|---|---|---|
| Before changing critical components | 995 backend tests passed, eight skipped, 94.07% statement coverage; 42 frontend unit tests passed | Original branch, prior to installing optional CPU Torch. TypeScript and production build also passed. |
| Final Python suite | **1,024 passed**, 93.48% statement coverage (85% gate), 12 warnings, 139.32 s | Linux, Python 3.12.14, NumPy 2.5.1, optional CPU PyTorch. Includes gradient, checkpoint, split, source, broker, target-alignment, risk, reporting and API tests. |
| Causality challenge | Passed | Fit a registered multi-head model on the synthetic campaign, mutate future prices in both assets, rebuild using the saved dataset spec. Earlier outputs matched exactly across every head and sampled decisions including probabilities matched. Later feature arrays changed. |
| Frontend | 42 unit tests passed; 12 Chromium end-to-end tests passed in 2.6 minutes; typecheck, ESLint and Next.js production build passed | Desktop and responsive cockpit. Browser gate includes separate CSV import-to-training and campaign-to-replay workflows. |
| SQLite migration and style | Alembic upgrade to head and check passed; no new upgrade operations. Ruff passed. | Local database; no schema migration necessary for the new file-based artifacts. |
| Checkpoint and queue | Exact NumPy epoch restoration, cache-corruption repair, duplicate-writer and worker-slot fixtures passed | CPU. The operating system releases SQLite writer locks when a process exits. No distributed concurrency claim. |
| Historical checkpoint compatibility | Re-scored 40 saved fits from an independent checkout of published revision 3c0613a, on copies of the original data and runs. JSON, Markdown and CSV exports each succeeded for all three campaigns. | Both control runs and all six SPY configurations retained their prediction losses. Higher bootstrap resolution applied only to reported uncertainty. |
| Economic integration | Recorded 419 SPY decision opportunities for each of three simulated accounts. Fills, no-orders and rejections persist in the trace. | Benchmark-v2, one illustrative, unselected seed. No statistical inference from account ranking. |
| Unseen asset | Five SPY-trained fits scored once on 626 TLT dates. None established superiority over the three reference predictors. | Separate historical protocol registered before acquiring TLT. |

## CPU microbenchmarks

Run from backend with the project environment active: `OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python benchmarks/integrity_kernels.py`. For the baseline, run the **same script** with its import path pointing at backend from `3e81bfe`. Each kernel gets one warm-up, seven timed iterations and an independent Python peak-allocation measurement. The seed and input sample counts are fixed. Shared-host timings vary.

| Computation | Baseline median | Hardened median | Python allocation peak before → after | Output check |
|---|---:|---:|---|---|
| Select 6,000 sessions, 200-bar lookback | 77.43 ms | 2.52 ms | 356,072 → 355,992 bytes | Exactly 5,794 training rows in both implementations |
| Bootstrap 2,000 dates × 3 observations, 1,000 resamples | 15.44 ms | 1.11 ms | 32,915,119 → 2,273,277 bytes | Interval endpoints agreed within 4 × 10⁻¹⁷ |

A separate earlier timing run measured 49.17 → 2.75 ms and 14.66 → 1.49 ms respectively. The memory result concerns Python-tracked allocations. These are isolated kernel timings and do not estimate training throughput, end-to-end UI speed or GPU acceleration.

## Limits of this verification

The Windows launcher, NVIDIA driver, CUDA out-of-memory behavior on physical hardware and training speed on the intended laptop were not exercised here. Licensed data stays local; exact reconstruction requires archived inputs. No protected final window was accessed, frozen or scored. An independent academic reviewer still needs to assess the contribution boundaries, proposed study design and conclusions. Unit or browser tests cannot establish market profitability.

## Re-run the gates

From backend run `python -m ruff check .`, `python -m alembic upgrade head`, `python -m alembic check` and `python -m pytest`. From frontend run `npm ci`, `npm run typecheck`, `npm run lint`, `npm test`, `npm run build`, `npx playwright install chromium`, then `npm run e2e` with MRTL_PYTHON pointing at the backend interpreter. The browser suite uses isolated generated data and local services.
