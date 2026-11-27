# Shared data and results

Each teammate trains locally. `python -m learning.hub` (run from `backend/`)
keeps what must be common in git, so results from different machines are
comparable and visible to everyone.

| What | Where | Rule |
|---|---|---|
| Code (models, tokenizer, configs) | git | Every run records its `commit` |
| Identity of the raw CSVs and split | `backend/config/data_manifest.json` (git) | Changed only on purpose, by one person |
| Run metrics | `results/<study-uuid>.csv` (git) | One file per complete study, never overwritten |
| Raw CSVs | passed once between teammates (USB, school server) | Checked with `verify`; never committed |
| Optional: full study folders, fine-tuned LLM | private Hugging Face repos | See below |

Tokenizer bins and the MLP normalizer are fitted on the training windows only,
so they follow from data + split + code. Each run stores a `fingerprint`
(`data`, `split`, `preprocessing` hashes); the leaderboard groups runs by it and
warns when several datasets are mixed. Synthetic smoke-test studies are not
exported.

## Setup

1. The data owner freezes the CSVs once and commits the manifest:

```powershell
python -m learning.hub manifest     # writes config/data_manifest.json
git add config/data_manifest.json; git commit -m "Freeze data v1"
```

2. The teammate copies the CSVs into `backend/data/raw/yfinance/`, then:

```powershell
git pull
python -m learning.hub verify       # must say "matches the shared manifest"
```

Re-downloading from yfinance is not enough: adjusted prices change over time.

## Daily loop

```powershell
git pull
# ... train locally (UI or run_study.py) ...
python -m learning.hub export       # writes results/<uuid>.csv + leaderboard
git add ../results; git commit -m "Results: <what you ran>"; git push
```

`export` uses your `git config user.name` as contributor (`--author` to change
it) and skips running, queued and synthetic studies. Because each study has
its own file, two people pushing results never conflict.

`python -m learning.hub leaderboard` rebuilds `data/leaderboard.csv` (one row
per run: contributor, AUC with interval, accuracy versus always-up, log-loss
versus constant, selected epoch, strategy gain, hashes) and
`data/leaderboard_summary.csv` (seeds aggregated per data/split/label/model/
variant) from `results/` plus any local study not exported yet. Both are
regenerated, never edited, and not committed.

## Optional: Hugging Face Hub

Only needed for what does not fit in git: full study folders with checkpoints
(to open a teammate's run in the Research UI) and fine-tuned LLM weights.

```powershell
pip install -e ".[hub]"
hf auth login
$env:MARKETGPT_HUB_REPO = "your-team/marketgpt-shared"        # private dataset repo
$env:MARKETGPT_HUB_MODEL_REPO = "your-team/marketgpt-models"  # private model repo

python -m learning.hub push --dry-run; python -m learning.hub push
python -m learning.hub pull
python -m learning.hub push-model path\to\save_pretrained_folder --name lora-v1
python -m learning.hub pull-model --name lora-v1   # -> data/models/lora-v1
```

Only complete folders are pushed, existing ones are never re-uploaded, and the
tool refuses public repos.

## Rules

- Only one person publishes a new data version (`manifest`).
- The yfinance data is approved for local educational use only: never commit
  the CSVs, and keep any Hub repo private to the team.
- The protected holdout is never used for model selection.
