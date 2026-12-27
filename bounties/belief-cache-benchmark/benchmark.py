# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run the fixture offline and print one CSV row per size and strategy."""

import csv
import gc
import statistics
import sys
import tracemalloc
from time import perf_counter_ns

from belief import Graph, MODES, TRACE, ZONE

SIZES = (16, 128, 1024)
# Both tenants receive the same trace. Each round updates 16 distinct rooms
# per tenant, independent of background graph size.
STREAM = [(tenant, room, source, tick, score, actual)
          for source, tick, score, actual in TRACE["events"]
          for room in range(16) for tenant in range(2)]


def run(size, mode, reference):
    gc.collect()
    tracemalloc.start()
    graph = Graph(size, mode)
    for event in STREAM:
        graph.apply(*event[:-1])
    retained = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    del graph

    elapsed = []
    predictions = []
    for trial in range(3):
        graph = Graph(size, mode)
        for tenant, room, source, tick, score, _ in STREAM:
            start = perf_counter_ns()
            changed = graph.apply(tenant, room, source, tick, score)
            duration = perf_counter_ns() - start
            if changed:
                elapsed.append(duration)
            if trial == 0:
                i = tenant * size + room
                predictions.append((graph.views[i], graph.zones[i // ZONE]))

    if mode == "full":
        reference[:] = predictions
    correct = sum((view[0] > 0) == event[-1]
                  for (view, _), event in zip(predictions, STREAM, strict=True))
    pairs = list(zip(predictions, reference, strict=True))
    errors = sum((a[0] > 0) != (b[0] > 0) for (a, _), (b, _) in pairs)
    mismatches = sum(a[1:] != b[1:] for (a, _), (b, _) in pairs)
    zone_errors = sum(x != y for (_, x), (_, y) in pairs)
    mae = statistics.mean(abs(a[0] - b[0]) for (a, _), (b, _) in pairs)
    if mode in ("local", "guard") and predictions != reference:
        raise AssertionError(f"{mode} diverged from the full rebuild")
    return [size, mode, len(predictions), correct, errors, mismatches,
            zone_errors, round(mae, 4), graph.refills, len(elapsed),
            round(statistics.median(elapsed) / 1000, 3),
            round(statistics.quantiles(elapsed, n=100, method="inclusive")[94] / 1000, 3),
            round(retained / 1024, 1)]


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["rooms_per_tenant", "method", "queries", "correct", "decision_diff",
                  "source_time_diff", "zone_diff", "score_mae", "refills", "timed_updates",
                  "p50_us", "p95_us", "retained_KiB"])
    for size in SIZES:
        oracle = []
        for mode in MODES:
            out.writerow(run(size, mode, oracle))
