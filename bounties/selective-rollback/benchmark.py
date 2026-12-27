"""Compare selective undo with a fresh run that omits the disputed write."""

import csv
import json
import sys
from dataclasses import replace
from statistics import median
from time import perf_counter_ns

from learn import METHODS, PAIRS, empty, score, tasks, undo, write

SEEDS = range(8)


def fit(method, state, examples):
    for example in examples:
        state, _ = write(method, state, example)
    return state


def predict(method, state, queries):
    return [1 if score(method, state, q) >= 0 else -1 for q in queries]


def changes(left, right):
    return sum(a != b for a, b in zip(left, right, strict=True))


def packed(value):
    return len(json.dumps(value, default=vars, separators=(",", ":")).encode())


def trial(method, first, later, target):
    prefix = [row[0] for row in first]
    suffix = [row[0] for row in later]
    queries = [q for row in first + later for q in row[1:]]
    n = len(queries) // 2
    correct = [q.label for q in queries]
    checkpoint = fit(method, empty(method), prefix)
    clean = fit(method, empty(method), prefix + suffix)
    before = predict(method, checkpoint, queries)
    expected = predict(method, clean, queries)

    original = prefix[target]
    correction = replace(original, label=-original.label)
    edited, receipt = write(method, checkpoint, correction)
    accepted = predict(method, edited, first[target][1:])
    switched = changes(predict(method, checkpoint, first[target][1:]), accepted)
    end = fit(method, edited, suffix)
    disputed = predict(method, end, queries)

    start = perf_counter_ns()
    restored = undo(method, end, receipt)
    split = perf_counter_ns()
    replayed = fit(method, checkpoint, suffix)
    stop = perf_counter_ns()
    actual = predict(method, restored, queries)
    assert replayed == clean

    return {
        "learned": n - changes(before[:n], correct[:n]),
        "retained": n - changes(expected[:n], correct[:n]),
        "new": n - changes(expected[n:], correct[n:]),
        "corrected": switched,
        "poison_flips": changes(disputed, expected),
        "reset_old": changes(before[:n], expected[:n]),
        "reset_new": changes(before[n:], expected[n:]),
        "undo_old": changes(actual[:n], expected[:n]),
        "undo_new": changes(actual[n:], expected[n:]),
        "undo_ns": split - start,
        "replay_ns": stop - split,
        "undo_bytes": packed((end, receipt)),
        "replay_bytes": packed((checkpoint, suffix)),
    }


def results():
    for seed in SEEDS:
        a, b = tasks(seed)
        for order, first, later in (("AB", a, b), ("BA", b, a)):
            for method in METHODS:
                trials = [trial(method, first, later, i) for i in range(PAIRS)]
                row = {"seed": seed, "order": order, "method": method}
                for key in trials[0]:
                    values = [t[key] for t in trials]
                    if key.endswith(("_ns", "_bytes")):
                        row[key] = median(values)
                    elif key in ("learned", "retained", "new", "reset_old", "reset_new"):
                        row[key] = values[0]  # Clean path does not depend on the edit.
                    else:
                        row[key] = sum(values)
                yield row


if __name__ == "__main__":
    rows = list(results())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
