"""Run python benchmark.py for one CSV row per trial, size and method."""
# SPDX-License-Identifier: MIT OR Apache-2.0

import csv
import gc
import math
import random
import sys
from time import perf_counter_ns

from asof import GAP, WIDTH, Evidence, History, Replay, Report


def trace(boards, seed):
    """Two tenants use the same train numbers. Each round ends at a cutoff."""
    rng = random.Random(seed)
    rounds = [[] for _ in range(7)]
    for tenant in (0, 1):
        for train in range(boards * WIDTH):
            # Disjoint ranges make crossing a tenant boundary visible.
            p = 1 + rng.randrange(4) + 4 * tenant
            q = 1 + p % 4 + 4 * tenant
            base = Report(tenant, train, 0, 1, 1, p)
            if rng.random() < 0.8:
                rounds[0].append(base._replace(source=0, platform=q))
            rounds[1].append(base)
            if rng.random() < 0.5:
                # A real announcement about a later service, already known now.
                rounds[2].append(base._replace(effective=30, source=0, platform=q))
            corrected = base._replace(revision=3, platform=q)
            rounds[3].append(corrected)
            rounds[4].extend((base._replace(revision=2), corrected))
            if rng.random() < 0.75:
                rounds[5].append(
                    corrected._replace(revision=4)
                )  # same answer, new witness
            if rng.random() < 0.5:
                rounds[6].append(base._replace(revision=5))
    events, questions = [], []
    for batch in rounds:
        rng.shuffle(batch)
        events.extend(batch)
        for tenant in (0, 1):
            for board in range(boards):
                for when in (0, 30):
                    questions.append((tenant, board, when, len(events)))
    return events, questions


def platform(row):
    return row.platform if isinstance(row, Evidence) else row


def grade(rows, then, final, cutoffs):
    if not rows or not (len(rows) == len(then) == len(final) == len(cutoffs)):
        raise ValueError("expected aligned, nonempty board cells")
    counts = {
        "cells": len(rows),
        "at_cut": 0,
        "witness": 0,
        "both_absent": 0,
        "final": 0,
        "future": 0,
        "matched_future": 0,
        "gaps": 0,
    }
    for got, old, now, end in zip(rows, then, final, cutoffs):
        agrees = platform(got) == platform(old)
        future = isinstance(got, Evidence) and got.arrival > end
        counts["at_cut"] += agrees
        counts["witness"] += got == old
        counts["both_absent"] += got is None and old is None
        counts["final"] += platform(got) == platform(now)
        counts["future"] += future
        counts["matched_future"] += agrees and future
        counts["gaps"] += got == GAP
    return counts


def size_of(obj, seen):
    """Python object graph reachable through our dicts, lists and tuples."""
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(size_of(k, seen) + size_of(v, seen) for k, v in obj.items())
    elif isinstance(obj, (tuple, list)):
        size += sum(size_of(v, seen) for v in obj)
    return size


def p95(times):
    return sorted(times)[math.ceil(0.95 * len(times)) - 1]


def trial(store, events, questions):
    gc.collect()
    writes, reads, answers = [], [], []
    for event in events:
        start = perf_counter_ns()
        store.add(event)
        writes.append(perf_counter_ns() - start)
    for query in questions:
        start = perf_counter_ns()
        rows = store.board(*query)
        reads.append(perf_counter_ns() - start)
        answers.extend(rows)
    return answers, {
        "update_p95_ns": p95(writes),
        "board_p95_ns": p95(reads),
        "state_bytes": sys.getsizeof(store) + size_of(vars(store), set()),
    }


def runs(boards, repeats=3, seed=20261229):
    events, queries = trace(boards, seed)
    oracle = Replay()
    for event in events:
        oracle.add(event)
    then = [r for q in queries for r in oracle.board(*q)]
    final = [r for t, b, w, _ in queries for r in oracle.board(t, b, w, len(events))]
    ends = [q[3] for q in queries for _ in range(WIDTH)]
    variants = [
        ("replay", Replay),
        ("latest", lambda: History(1, hindsight=True)),
        ("last1", lambda: History(1)),
        ("last2", lambda: History(2)),
        ("last4", lambda: History(4)),
        ("all", History),
    ]
    for rep in range(repeats):
        # Rotate the measurement order without changing the underlying trace.
        offset = rep % len(variants)
        for name, factory in variants[offset:] + variants[:offset]:
            rows, stats = trial(factory(), events, queries)
            scores = grade(rows, then, final, ends)
            yield dict(
                seed=seed,
                trial=rep + 1,
                trains=boards * WIDTH * 2,
                events=len(events),
                method=name,
                **scores,
                **stats,
            )


if __name__ == "__main__":
    writer = None
    for n in (1, 4, 16):
        for result in runs(n):
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=result.keys(), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(result)
