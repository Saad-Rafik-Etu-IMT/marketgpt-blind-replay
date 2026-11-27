# Decision-and-argument LLM

`backend/src/llm/` prepares the fine-tuning of Meta Llama 3 8B Instruct (chosen by the team) for one task. Given ten facts about one anonymous asset, the model answers with a decision for the next session (long or flat), a probability of a rise, one to three facts supporting the decision and at most one fact pointing the other way.

Tranche L1, documented here, contains everything that runs without a GPU: fact sheets, prompts, datasets and the validator. Training and generation (QLoRA on the Tesla M40) arrive in L2.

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

Each folder holds `train.jsonl`, `dev.jsonl`, `eval.jsonl` and `manifest.json` (fingerprints, prompt hash, teacher metrics, counts, date ranges). `backend/data/llm/` is ignored by git.

## Licence

Llama 3 is used under the Meta Llama 3 Community License. Access on Hugging Face is gated per user. A distributed fine-tuned model must be named starting with "Llama 3", and related material must display "Built with Meta Llama 3". No weight, adapter or dataset is committed.

## Code

| File | Role |
| --- | --- |
| `facts.py` | Fact catalogue, formatting, train-only percentiles, sheets |
| `prompts.py` | System prompt, chat messages, answer serialization |
| `dataset.py` | Teacher, occlusion, targets for both modes, rows, writer, command line |
| `validator.py` | Validity and faithfulness checks |

Tests: `test_llm_facts.py` (formatting, percentiles, anonymity, independence from later bars), `test_llm_validator.py` (each rule), `test_llm_dataset.py` (counts, chronology, anonymity, valid targets, citations following contributions, outcome-independent citations, determinism, command line).
