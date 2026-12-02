"""Run from backend with PYTHONPATH=. Single-thread, seeded synthetic timing fixtures."""

import json
import statistics
import time
import tracemalloc

import numpy as np
import pandas as pd

from src.data.split import load_split_config
from src.datasets.examples import ContextRule, select_examples
from src.evaluation.stats import block_bootstrap_mean


def main():
    dates = pd.bdate_range("1994-01-03", periods=6000).date
    rows = np.repeat(np.arange(2000), 3)
    deltas = np.random.default_rng(42).normal(size=len(rows))
    split = load_split_config()
    jobs = {
        "partition_6000_200": lambda: len(
            select_examples(
                dates, split, lookback=200, horizon=6, context=ContextRule.OWN_PARTITION
            ).train
        ),
        "bootstrap_2000x3_1000": lambda: block_bootstrap_mean(
            deltas, rows, block=20, n_boot=1000
        ),
    }
    for name, run in jobs.items():
        result = run()
        times = []
        for _ in range(7):
            start = time.perf_counter()
            run()
            times.append(time.perf_counter() - start)
        tracemalloc.start()
        run()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(
            json.dumps(
                {
                    "kernel": name,
                    "median_seconds": statistics.median(times),
                    "peak_bytes": peak,
                    "result": result,
                }
            )
        )


if __name__ == "__main__":
    main()
