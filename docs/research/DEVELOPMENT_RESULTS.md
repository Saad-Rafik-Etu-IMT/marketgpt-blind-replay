# Development results · SPY and diagnostic controls

**Decision: zero cohorts qualified for independent confirmation.** Price structure had the smallest SPY ensemble loss, but its paired interval against returns alone crossed zero. The noise control did not beat the class prior. The positive control detected deliberately introduced autocorrelation and logistic regression exploited it more effectively.

The implementation ledger specified these three recipes before scoring. The forty CPU fits used the small MLP, seeds 0–4 and up to eight epochs. Observe through close t, classify the sign of the adjusted open t+1 to open t+2 return. Report log loss for the mean predicted probabilities. Every method in a comparison sees the same rows. The validation period was already available to development.

| Source / profile | Sessions | MLP log loss | Best simple predictor | Simple loss | Paired MLP minus simple, adjusted 95% interval | Paired change vs returns alone, adjusted 95% interval |
|---|---:|---:|---|---:|---|---|
| synthetic_signal / returns_only_v1 | 651 | 0.46394 | logistic_regression | 0.44120 | +0.02274 [0.01022, 0.03437] | — |
| synthetic / returns_only_v1 | 651 | 0.70035 | class_frequency | 0.69285 | +0.00751 [-0.00002, 0.01511] | — |
| SPY / returns_only_v1 | 419 | 0.69091 | decision_stump | 0.68574 | +0.00517 [-0.01318, 0.02428] | — |
| SPY / returns_plus_trend | 419 | 0.69376 | class_frequency | 0.68756 | +0.00620 [-0.01243, 0.02275] | +0.00285 [-0.01696, 0.02129] |
| SPY / returns_plus_volatility | 419 | 0.69480 | decision_stump | 0.68574 | +0.00906 [-0.01095, 0.02663] | +0.00389 [-0.01421, 0.02094] |
| SPY / returns_plus_price_structure | 419 | 0.68995 | decision_stump | 0.68574 | +0.00421 [-0.01335, 0.02024] | -0.00096 [-0.02060, 0.01636] |
| SPY / returns_plus_volume | 419 | 0.69495 | decision_stump | 0.68574 | +0.00921 [-0.00942, 0.02776] | +0.00404 [-0.01022, 0.01772] |
| SPY / returns_plus_statistics | 419 | 0.69773 | decision_stump | 0.68574 | +0.01199 [-0.00713, 0.03156] | +0.00682 [-0.00858, 0.02115] |

The two generated controls each have 1,302 observations on 651 market dates. SPY has 6,780 daily bars from 1993-01-29 through 2019-12-31. The 692 validation bars yield 419 eligible decisions after the common 271-session feature context and label boundary. The five seed estimates share the same market observations.

The initial 1,000-draw analysis had about one draw per corrected tail for 23 SPY contrasts. The separate review re-scored the saved checkpoints on identical data, using 18,400 draws for SPY and 2,400 for each control. The table uses these revised date-block percentile intervals (block length 10). They account for the within-campaign family. A single asset and one historical period leave cross-market generalization unresolved.

## Economic check

One fixed, unselected returns-only seed (0) was replayed on SPY through the cash-constrained benchmark-v2 broker. It has a 1 bp spread, zero explicit fee per unit, and a 0.5% cash reserve. Values are simulated total-return index units. The final close and final target-horizon open are different marks.

| Player | Decisions | Last snapshot gain | Final target-horizon open gain | Maximum drawdown |
|---|---:|---:|---:|---:|
| Registered MLP | 419 | -1.01% | -1.01% | 21.14% |
| ma_crossover_20_50 | 419 | 14.79% | 14.59% | 9.00% |
| buy_and_hold | 419 | 25.23% | 25.02% | 19.23% |

Rejected orders and uninvested cash affect realized results. The saved outcome counts accompany the aggregate evidence. These three accounts have different exposures. They do not establish risk-adjusted superiority.

## Reproduction and data identity

Model training revision: `30627e88f844b0515e37567e73c03658dbbcbdb2`. Review and saved-checkpoint evaluation: `3c0613a9d901ce2658e6bd8feb6a2e3a05bfd4b0`. Summed recorded fit times: Synthetic positive control 0.77 s, Synthetic negative control 0.71 s, Feature family ablation 4.74 s. They exclude evaluation and UI time.

Retained normalized SPY CSV: `6c42ae32583ec0ffa6cabdd63ff63b3de690af4261da4dd23edfab73b929426c`, yfinance 1.8.0, retrieved 2026-12-01T19:48:01.430363Z. A prior retrieval of the same symbol and dates yielded a different digest. The cause was not established. Re-fetching prices cannot guarantee exact reproduction. Use the retained vintage for exact comparisons.

See [aggregate evidence](development_evidence.json) for each spec, source and dataset fingerprint, per-seed losses, contrasts and execution outcomes. Use the [local guide](LOCAL_LAB_GUIDE.md) for the three headless commands. No protected data or scores are included.

## Secondary transfer study

After the SPY ablation, a [separate protocol](TRANSFER_PROTOCOL.md) specified one transfer test before acquiring TLT. Five new eight-epoch fits used SPY for training and inner selection. TLT supplied only the 626 eligible historical evaluation dates. This brings the executed total to **45 model fits**. The predeclared hypothesis did not meet its criterion.

| Unseen TLT, common dates | Log loss | MLP minus reference, simultaneous 95% interval |
|---|---:|---|
| SPY-trained MLP ensemble | 0.69502 | — |
| class_frequency | 0.69317 | +0.00186 [-0.00766, 0.01103] |
| logistic_regression | 0.69446 | +0.00056 [-0.00543, 0.00660] |
| decision_stump | 0.69494 | +0.00009 [-0.00980, 0.00995] |

All three intervals include zero. The result provides no basis to promote this configuration; the range still admits small gains or losses. The TLT source contained 4,387 development bars and zero final-test rows. Both inputs kept their original CSV hashes. [Transfer evidence](transfer_evidence.json) includes the complete spec, source and dataset identities, fit time, cohort screening reasons and per-seed losses.
