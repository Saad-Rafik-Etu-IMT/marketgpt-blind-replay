"""Screen cohorts on saved development evidence. Individual seeds remain identifiable."""

from src.experiments.sources import SYNTHETIC, SYNTHETIC_SIGNAL


def screen_evidence(spec, partition, entries):
    rows = []
    for entry in entries:
        base = entry["baselines"][entry["strongest_baseline"]]
        comparison = base["comparison"]
        intervals = [
            b["comparison"].get("familywise", {}).get("interval", [None, None])
            for b in entry["baselines"].values()
        ]
        upper = (
            max(pair[1] for pair in intervals)
            if intervals and all(pair[1] is not None for pair in intervals)
            else None
        )
        reasons = []
        if set(spec.sources) & {SYNTHETIC, SYNTHETIC_SIGNAL}:
            reasons.append("Generated diagnostic control")
        if partition != "validation":
            reasons.append("Epoch selection used this partition")
        if len(entry["seeds"]) < 3 or set(entry["seeds"]) != set(spec.resolved_seeds):
            reasons.append("Requires a complete cohort of at least three seeds")
        if upper is None or upper >= 0:
            reasons.append(
                "Campaign-wide intervals do not establish lower loss against every baseline"
            )
        if any(
            b["seeds_better"] != len(entry["seeds"])
            for b in entry["baselines"].values()
        ):
            reasons.append("Seed-level improvements are inconsistent")
        if not spec.held_out_assets:
            reasons.append("Unseen-asset validation is absent")
        if "calibration" in entry:
            ece, reference = entry["calibration"].get("ece"), base["metrics"].get("ece")
            if ece is None or reference is None or ece > reference:
                reasons.append("Calibration did not match the reference")
        if "trading" in entry:
            cost_rows = entry.get("cost_sensitivity", [])
            if not cost_rows or any(
                c["model_ensemble"]["total_log_return_equal_weight"]
                <= c["exposure_matched"]["total_log_return_equal_weight"]
                for c in cost_rows
            ):
                reasons.append(
                    "Cost sweep did not improve on matched exposure throughout"
                )
        rows.append(
            {
                "feature_profile": entry["feature_profile"],
                "preset": entry["preset"],
                "target": entry["target"],
                "seeds": entry["seeds"],
                "loss": entry["loss"],
                "state": "evaluated" if reasons else "eligible_for_confirmation",
                "worst_familywise_upper": upper,
                "paired_dates": comparison["dates"],
                "reasons": reasons,
            }
        )
    # Loss scales differ between tasks. Rank within target only, with absent bounds last.
    rows.sort(
        key=lambda r: (
            r["target"],
            bool(r["reasons"]),
            r["worst_familywise_upper"] is None,
            r["worst_familywise_upper"] or 0,
            r["feature_profile"],
            r["preset"],
        )
    )
    return {
        "version": "development-screen-v1",
        "partition": partition,
        "candidates": rows,
        "eligible_count": sum(not r["reasons"] for r in rows),
        "unit": "preset and feature-profile seed cohort within one target",
        "confirmation": "Independent student review required before a prospective decision",
    }
