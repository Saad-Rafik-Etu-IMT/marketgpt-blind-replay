# Shared data and results

Each teammate trains locally. `python -m learning.hub` keeps the parts that
must be common in one place, so results from different machines are
comparable and visible to everyone.

| What | Where | Rule |
|---|---|---|
| Code (models, tokenizer, configs) | git | Every run records its `commit` |
| Identity of the raw CSVs and split | `backend/config/data_manifest.json` (git) | Changed only on purpose, by one person |
| Raw CSVs | private Hub dataset repo, `raw/yfinance/` | Uploaded once with `--include-raw`; team-only |
| Finished studies and experiments | private Hub dataset repo, `studies/`, `experiments/` | Append-only: complete folders only, never re-uploaded |
| Fine-tuned LLM weights | private Hub model repo, one sub-folder per model | `push-model` / `pull-model` |

Tokenizer bins and the MLP normalizer are fitted on the training windows only,
so they follow from data + split + code. Each run now stores a `fingerprint`
(`data`, `split`, `preprocessing` hashes); the leaderboard groups runs by it and
warns when several datasets are mixed.

## One-time setup

1. One person creates a **private** dataset repo (for example
   `your-team/marketgpt-shared`) and a private model repo
   (`your-team/marketgpt-models`) on huggingface.co, or lets the first `push`
   create them, then adds the teammate (an organization is simplest).
2. Everyone, from `backend/`:

```powershell
pip install -e ".[hub]"
hf auth login                       # token with write access
$env:MARKETGPT_HUB_REPO = "your-team/marketgpt-shared"
$env:MARKETGPT_HUB_MODEL_REPO = "your-team/marketgpt-models"
```

3. The data owner freezes and shares the CSVs once:

```powershell
python -m learning.hub manifest     # writes config/data_manifest.json -> commit it
python -m learning.hub push --include-raw
```

4. The teammate aligns their CSVs (theirs are backed up if they differ):

```powershell
git pull
python -m learning.hub pull --raw
python -m learning.hub verify       # must say "matches the shared manifest"
```

## Daily loop

```powershell
git pull
python -m learning.hub pull         # teammates' runs + leaderboard
# ... train locally (UI or run_study.py) ...
python -m learning.hub push --dry-run
python -m learning.hub push
```

Pulled studies appear in the local Research UI like your own.
`data/leaderboard.csv` has one row per run (contributor, AUC, accuracy versus
always-up, log-loss versus constant, selected epoch, strategy gain, hashes);
`data/leaderboard_summary.csv` aggregates seeds per data/split/label/model/variant.
Both are regenerated, never edited.

## Fine-tuned model

```powershell
python -m learning.hub push-model path\to\save_pretrained_folder --name lora-v1
python -m learning.hub pull-model --name lora-v1   # -> data/models/lora-v1
```

## Rules

- Only one person publishes a new data version (`manifest` + `push --include-raw`).
- Never push to a public repo; the tool refuses. The yfinance data is approved
  for local educational use only, so keep the repo restricted to the team.
- The protected holdout is never used for model selection.
