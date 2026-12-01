"""Adapter describing the timing and price conventions of registered student targets."""

from src.targets import Target, TargetKind


def target_contract(target: Target) -> dict:
    close_based = (
        target.kind is TargetKind.VOLATILITY or getattr(target, "source", "") == "close"
    )
    return {
        "version": "daily-observation-v1",
        "target_id": target.id,
        "observation": "through close[t]",
        "decision": "after close[t]",
        "earliest_fill": "open[t+1]",
        "measurement": "close-based forecast" if close_based else "open-to-open return",
        "entry_reference": "adjusted_close[t]" if close_based else "adjusted_open[t+1]",
        "exit_reference": "adjusted_close[t+h]"
        if close_based
        else "adjusted_open[t+1+h]",
        "horizons_sessions": list(target.horizons),
        "future_bars_required": target.horizon_bars,
        "holding_sessions": None if close_based else list(target.horizons),
        "definition": target.definition,
        "cost_hurdle_log_return": 0.0001
        if target.id == "direction_above_1bp_v1"
        else 0.0,
        "accounting": "dividend-adjusted total-return proxy",
        "broker_policy": "long_flat_p_up_0.5"
        if target.id == "direction_binary_v1"
        else None,
        "broker_costs": "benchmark profile per fill; independent of target hurdle",
    }
