# Decision-and-argument LLM

`backend/src/llm/` prepares the fine-tuning of Meta Llama 3 8B Instruct (chosen by the team) for one task. Given ten facts about one anonymous asset, the model answers with a decision for the next session (long or flat), a probability of a rise, one to three facts supporting the decision and at most one fact pointing the other way.

Tranche L1 contains everything that runs without a GPU: fact sheets, prompts, datasets and the validator. Tranche L2 adds the fine-tuning, generation and GPU-check scripts (`backend/learning/llm/`) and the evaluation of the generated answers (`src/llm/evaluate.py`). Every script was run end to end on CPU with a miniature Llama; the 8B runs are to be launched on the Tesla M40.

## Fact sheet

Ten single-column features from the [feature catalogue](features.md). Values are point-in-time (bars up to t only). Percentiles are fitted on inner-training rows only.

| Id | Feature | Shown as | Conventional reading (outcome mode only) |
| --- | --- | --- | --- |
| F1 | `cum_return_5` | `+1.83%` | momentum: high favours a rise |
| F2 | `cum_return_20` | `-17.22%` | momentum: high favours a rise |
| F3 | `dist_sma_50` | `-3.18%` | trend: above the average favours a rise |
| F4 | `dist_sma_200` | `-6.29%` | trend: above the average favours a rise |
| F5 | `rsi_14` | `63.2` | reversal: low (oversold) favours a rise |
| F6 | `up_fraction_20` | `55%` | momentum: high favours a rise |
| F7 | `realized_vol_20` | `2.09%` | risk: low volatility favours holding |
| F8 | `vol_ratio_5_20` | `1.15` | risk: falling short-term volatility favours holding |
| F9 | `drawdown_252` | `-12.76%` | risk: shallow drawdown favours holding |
| F10 | `volume_z_20` | `-1.75` | none |

Each line reads `F5 | RSI 14 | 63.2 | percentile 70 (typical)`. Levels: very low below the 10th percentile, low below the 30th, typical up to the 70th, high up to the 90th, very high above.

The sheet never contains a ticker or a date. Asset and date are kept in the example metadata, outside the prompt, for chronology and bootstrap blocks.

## Answer format

```json
{"decision": "flat", "probability": 0.454,
 "for": [{"fact": "F10", "value": "-1.75", "argument": "Volume z-score over 20 is very low at -1.75, which weighs towards staying flat."}],
 "against": [{"fact": "F5", "value": "63.2", "argument": "RSI 14 is high at 63.2, which weighs towards a rise."}]}
```

The system prompt (`prompts.py`, version `decision-v1`) describes this format. Prompts and answers are in English, where Llama 3 8B is strongest.

## Where the targets come from

An answer needs a decision and arguments. Arguments have no ground truth in market data, so the dataset offers two modes on the same rows.

**`teacher` (main).** An MLP ensemble (preset `small`, 5 seeds) is trained on the ten facts. For each row:

- decision and probability = the ensemble's;
- supporting facts = up to three facts whose occlusion moves the probability most in the decided direction;
- counter-fact = the strongest fact pushing the other way.

Occlusion replaces one standardized fact by 0, its inner-training mean, and records p(x) minus p(occluded x). The LLM never sees the teacher at inference: it must reproduce the decision and the reasons from the facts alone. Fidelity to the teacher is therefore measurable.

**`outcome` (comparison).** The decision is the realized direction of the executed return, log(adj_open[t+2] / adj_open[t+1]). The cited facts are chosen before looking at the outcome: the four most extreme facts that have a conventional reading. The outcome only decides on which side each is listed. No probability is given. Choosing the arguments after seeing the outcome would teach rationalization, so it is not done.

## Rows

| Set | Source | Size (default) | Sampling |
| --- | --- | ---: | --- |
| `train` | inner_train, first 85 % of dates | 1500 | balanced long/flat |
| `dev` | inner_train, last 15 % of dates, after a 5-date embargo | 200 | balanced long/flat |
| `eval` | inner_validation | 300 | random, natural shares, same rows in both modes |

The validation and test parts are never built.

## Validator

`validate(answer, sheet, mode, contributions=None)` returns `valid` and, when contributions are supplied, `faithful`.

An answer is valid when:

- it is a JSON object with exactly `decision`, `probability`, `for`, `against`;
- the decision is `long` or `flat`, and the probability is in [0, 1] with long exactly when it is at least 0.5 (null allowed in outcome mode);
- `for` cites 1 to 3 facts (0 allowed in outcome mode), `against` at most 1, no fact twice;
- every cited fact exists and its value is copied exactly;
- every number in an argument is the cited value or a number of the fact's label (the 20 of "20-session return");
- no year, month name, ticker or other upper-case token (RSI excepted).

Faithful means every supporting fact pushes the teacher's probability in the decided direction and the counter-fact pushes the other way. An invalid answer is never repaired: the application falls back to the measured template.

Every generated target passes the validator; the builder refuses otherwise.

## First dataset on the 6 ETFs

SPY, IEF, QQQ, XLE, GLD, EEM. Built in about 14 s on CPU.

| Set | Dates | Examples | Long |
| --- | --- | ---: | ---: |
| train | 1994-03 to 2009-08 | 1500 | 750 |
| dev | 2009-08 to 2012-05 | 200 | 100 |
| eval (teacher) | 2013-06 to 2016-12 | 300 | 274 |
| eval (outcome) | same rows | 300 | 147 |

The teacher matches the T7 finding. On inner validation (5424 rows) its log loss is 0.6924 against 0.6919 for the class frequency, its AUC 0.501, and it says long 90 % of the time. The LLM therefore learns to reproduce and argue a decision rule that has no measurable predictive value. The arguments are faithful to that rule; they are not evidence of skill.

An example is about 2000 characters, system prompt included (765). That is roughly 500 Llama 3 tokens; the exact count comes with the tokenizer in L2.

## Commands

```bash
cd backend
python -m src.llm.dataset --data-dir data --mode teacher --out data/llm/teacher
python -m src.llm.dataset --data-dir data --mode outcome --out data/llm/outcome
```

Each folder holds `train.jsonl`, `dev.jsonl`, `eval.jsonl` and `manifest.json` (fingerprints, prompt hash, teacher metrics, counts, date ranges, inner-training share of rises, median value of each fact). `backend/data/llm/` is ignored by git.

## Fine-tuning (L2)

`learning/llm/finetune.py` trains LoRA matrices on a frozen base model.

- **Loss.** Cross-entropy on the answer tokens and the closing `<|eot_id|>` only. Prompt tokens get the label -100. An example longer than `--max-length` (768 by default) is dropped and counted, never truncated.
- **QLoRA.** `--four-bit` loads the base weights in NF4 with double quantization (bitsandbytes). LoRA matrices, compute and optimizer stay in `--dtype`, float32 by default: the M40 (Maxwell, compute capability 5.2) has no bfloat16 and fp16 training of Llama 3 can overflow.
- **Default settings.** LoRA rank 16, alpha 32, dropout 0.05 on the seven projections of every block (q, k, v, o, gate, up, down). AdamW, learning rate 2e-4, 3 % linear warm-up then cosine decay to 10 %, gradient clipping at 1.0. Batch 1 with 8 accumulation steps, 2 epochs: about 375 optimizer steps on 1500 examples. Gradient checkpointing on GPU.
- **Selection.** Dev loss every 50 steps; the adapter with the lowest dev loss is kept. Eval rows are never read. `--max-minutes` stops between steps.
- **Output.** `adapter/` (LoRA weights and tokenizer) and `train_manifest.json`: name `Llama-3-MarketGPT-decision-lora`, licence note, data hashes, full configuration, trainable parameter count, loss history, environment (GPU, capability, versions), peak memory.

## Generation

`learning/llm/generate.py` answers the eval rows greedily (no sampling), with or without an adapter. Without an adapter it gives the zero-shot reference of the base model.

With `--counterfactual N`, the first N rows also get two short variants. In each, one fact is replaced by its inner-training median (percentile 50, typical), the text counterpart of the teacher's occlusion:

- `occlude-top`: the fact the teacher relies on most;
- `occlude-low`: the fact it relies on least.

Variants stop after 24 tokens, enough for the decision and the probability. The output file is appended line by line and a rerun skips finished answers, so a run on the shared server can be stopped and resumed.

## Evaluation of the answers

`python -m src.llm.evaluate --data ... --generations ... --out report.json` (pure NumPy, no GPU).

| Block | Measures |
| --- | --- |
| Validity | Share of answers the validator accepts; first error of the others by category (not JSON, value not copied, invented number, date, ticker...) |
| Teacher fidelity (teacher mode) | Same decision as the teacher; mean absolute probability gap; precision and recall of the supporting facts against the teacher's; share of faithful answers |
| Decisions | Accuracy against the realized direction, compared with always long and the teacher; log loss compared with the class frequency and the teacher. Paired date-block bootstrap from T7, blocks of 10 dates |
| Counterfactual | Mean probability shift when the top or the low fact is neutralized; share of rows where the top fact moves the probability more; decision flip rates; share of shifts in the teacher's direction; correlation with the teacher's contribution |

An invalid answer counts as the application's fallback (always long, class-frequency probability) in the decision block. Rows without a generation are excluded and counted.

## GPU check

`learning/llm/probe_gpu.py` runs in two stages.

1. Seconds: torch and CUDA versions, GPU name, compute capability, memory, bfloat16 support, a 4-bit bitsandbytes matmul on the GPU.
2. With `--model`, about 15 minutes: load in 4 bit, time a 50-token generation, run 10 QLoRA steps on real examples. It reports tokens per example, seconds per optimizer step, peak memory and an estimate of minutes per epoch.

Any failure is written in the JSON report instead of stopping the script.

## Running on srv-fisati

1. Accept the licence on the Hugging Face model page and create a read token. Each person who downloads the model needs their own access.
2. In the server venv, install torch from the cu118 index (Maxwell kernels), then the extra: `pip install -e "backend[llm]"`. Log in with `hf auth login` (older versions: `huggingface-cli login`).
3. The model weighs about 16 GB. Check the space with `df -h ~` and point `HF_HOME` to a folder with at least 25 GB free.
4. Copy `backend/data/llm/teacher` and `backend/data/llm/outcome` to the same place on the server.
5. From `backend/`, on the M40 only:

```bash
export CUDA_VISIBLE_DEVICES=2
M=meta-llama/Meta-Llama-3-8B-Instruct
python learning/llm/probe_gpu.py --model $M --data data/llm/teacher > probe.json

python learning/llm/generate.py --four-bit --data data/llm/teacher \
    --out data/llm/runs/zero-shot/generations.jsonl --counterfactual 100
python learning/llm/finetune.py --four-bit --data data/llm/teacher \
    --out data/llm/runs/teacher-r16
python learning/llm/generate.py --four-bit --adapter data/llm/runs/teacher-r16/adapter \
    --data data/llm/teacher --out data/llm/runs/teacher-r16/generations.jsonl --counterfactual 100

python -m src.llm.evaluate --data data/llm/teacher \
    --generations data/llm/runs/teacher-r16/generations.jsonl \
    --out data/llm/runs/teacher-r16/report.json
```

Use `tmux` or `nohup` for the long commands. Run the probe first: if bitsandbytes fails on the M40 or the time per epoch is unreasonable, stop and decide before training. The outcome arm uses the same commands with `data/llm/outcome`.

Adapters, generations and reports stay in `data/llm/runs/`, never committed.

## Miniature model

`learning/llm/tiny.py` builds a Llama with random weights (2 layers, dimension 64, about 150 000 parameters) and a byte-level BPE tokenizer trained on the prompts, with the Llama 3 special tokens and chat template. Nothing is downloaded. It lets every script run on CPU in seconds. In the tests it memorizes two examples with LoRA and reproduces them exactly, which proves the label mask, the adapter saving and reloading, and the generation path.

## Licence

Llama 3 is used under the Meta Llama 3 Community License. Access on Hugging Face is gated per user. A distributed fine-tuned model must be named starting with "Llama 3", and related material must display "Built with Meta Llama 3". No weight, adapter or dataset is committed.

## Code

| File | Role |
| --- | --- |
| `src/llm/facts.py` | Fact catalogue, formatting, train-only percentiles, sheets |
| `src/llm/prompts.py` | System prompt, chat messages, answer serialization |
| `src/llm/dataset.py` | Teacher, occlusion, targets for both modes, rows, writer, command line |
| `src/llm/validator.py` | Validity and faithfulness checks |
| `src/llm/evaluate.py` | Scoring of generations: validity, teacher fidelity, decisions with bootstrap, counterfactuals |
| `learning/llm/common.py` | Chat template, tokenization with answer-only labels, model and LoRA loading, environment |
| `learning/llm/finetune.py`, `generate.py`, `probe_gpu.py`, `tiny.py` | The scripts above |

Tests: `test_llm_facts.py` (formatting, percentiles, anonymity, independence from later bars), `test_llm_validator.py` (each rule), `test_llm_dataset.py` (counts, chronology, anonymity, valid targets, citations following contributions, outcome-independent citations, determinism, command line), `test_llm_evaluate.py` (perfect copy, error categories, outcome mode, counterfactual shifts), `test_llm_training.py` (Llama 3 template, label mask, schedule, overfit then valid generation, variants and resume, probe on CPU; skipped without torch, run in the optional-model CI job).
