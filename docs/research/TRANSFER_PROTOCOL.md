# Secondary development protocol · SPY to TLT

Register before acquiring or scoring the transfer dataset. This diagnostic is motivated by the single-asset limitation in the primary SPY study. The SPY finding is already known. The bond ETF TLT is designated as the sole unseen asset because its economic exposure differs from SPY. This is a separate historical development comparison.

Fit the small binary-direction MLP and statistical references using the retained SPY vintage, the returns-only profile, five seeds 0–4, eight epochs, standard scaling and CPU. Exclude all TLT rows from model fitting, epoch selection, calibration and target fitting. Score TLT once on the pre-existing 2017–2019 validation window, with the original own-partition context rule and the common next-open to following-open target. Use date-block paired log loss against the class-frequency, logistic and decision-stump references. Report the full comparison family regardless of sign. The hypothesis is that the SPY-trained ensemble has lower log loss than each of those references on TLT. No tuning, candidate promotion or change to the original SPY analysis follows this diagnostic.

The executed [transfer evidence](transfer_evidence.json) and [results table](DEVELOPMENT_RESULTS.md#secondary-transfer-study) are now available.
