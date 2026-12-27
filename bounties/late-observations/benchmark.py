"""Run the same generated correction traces through all three implementations."""

import csv
import gc
import random
import statistics
import sys
import tracemalloc
from time import perf_counter_ns

from belief import Full, Reading, Tree, Window


def fixture(size, seed):
    rng = random.Random(seed)
    state = rng.randrange(2)
    events, truth = [], []
    for tick in range(size):
        if rng.random() < 0.025:
            state ^= 1
        truth.append(state)
        source = "beam" if tick % 2 else "camera"
        value = state ^ (rng.random() < 0.15) if rng.random() < 0.125 else None
        events.append(Reading(0, source, value))

    # Each of the last 64 slots receives one late observation or retraction.
    updates = []
    for tick in rng.sample(range(size - 64, size), 64):
        value = truth[tick] if rng.random() < 0.25 else None
        updates.append((tick, Reading(1, events[tick].source, value)))
    return events, updates, state


def trial(size, seed):
    events, updates, truth = fixture(size, seed)
    for method in (Full, Window, Tree):
        gc.collect()  # Clear cached tuples before measuring the retained index.
        tracemalloc.start()
        model = method(events)
        allocated, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        estimates, times = [], []
        for tick, event in updates:
            start = perf_counter_ns()
            prediction = model.update(tick, event)
            times.append(perf_counter_ns() - start)
            estimates.append(prediction)

        if method is Full:
            reference = estimates
        errors = [abs(a - b) for a, b in zip(estimates, reference)]
        decisions = [p >= 0.5 for p in estimates]
        yield (
            size,
            seed,
            method.__name__,
            sum(d == truth for d in decisions),
            sum(d != (p >= 0.5) for d, p in zip(decisions, reference)),
            statistics.mean(errors),
            max(errors),
            statistics.median(times),
            statistics.quantiles(times, n=100, method="inclusive")[94],
            allocated,
        )


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "slots",
            "seed",
            "method",
            "correct",
            "disagreements",
            "mae",
            "max_error",
            "median_ns",
            "p95_ns",
            "index_bytes",
        ]
    )
    for slots in (128, 1024, 8192):
        for seed in range(16):
            out.writerows(trial(slots, seed))
