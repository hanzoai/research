# Withdrawing one update after learning another task (#7)

A correction to task A is withdrawn after training on B. Can we recover the
predictions we would have made without that correction, including the new
answers on B? Run from this directory with Python 3.10+ and its standard library.

```sh
python -m unittest -v
python benchmark.py > run.csv
```

## A case where undoing the update loses a later answer

Run `trial("adapt", *tasks(0), 0)` with the functions from `benchmark`.
Undo restores all 16 old answers, yet one of the 16 newer answers differs from
clean training. The correction changed the residual used to train on B.
Subtracting its own gradient leaves that effect behind.

| Method | Old correct before / after B | New correct | New disagreements after reset | Old / new disagreements after undo |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 116 / 116 | 116 | 0 | 0 / 0 |
| Retrieval | 256 / 256 | 256 | 152 | 0 / 0 |
| Explicit memory | 256 / 256 | 256 | 140 | 0 / 0 |
| Fast weights | 256 / 238 | 238 | 138 | 0 / 0 |
| Adaptation | 256 / 202 | 256 | 151 | 89 / 75 |

Totals from [results.csv](results.csv). Both orders are included. Each clean
or checkpoint column has 256 queries. Each undo column has 2,048 comparisons
because each of the eight first-task writes is corrected in a separate trial.
These trials reuse queries. The frozen control agrees with its own replay
even though it gets fewer than half the labels right.

## Reproducing the splits and measurements

`learn.tasks(seed)` generates eight pairs of keys for seeds 0–7. Each pair
shares one feature across tasks and each key has a private feature. Each key
also gets a random prior of ±0.25. The write uses feature strengths (1, 1).
The two held-out views use (0.5, 1.5) and (1.5, 0.5) with the same label.
Only the first view is written. The two tasks have disjoint keys.

The frozen score is the prior. Retrieval keeps the examples and returns the
nearest label, breaking ties by recency. Explicit memory overwrites a key.
The two linear models add a 25-weight readout to the prior. Fast weights add
`label * x / ||x||²`. Adaptation uses the current prediction error in place
of the label. This is a supervised test-time update.

- `learned`, `retained` and `new` count correct answers on the clean path.
- `corrected` counts targeted answers that switch on receiving a flipped
  label. Treating that same write as bad input, `poison_flips` counts all
  answers changed after the second task relative to clean training.
- `reset_*` restores the checkpoint before the edit. `undo_*` removes only
  the edited example, reinstates the old key value, or subtracts the recorded
  weight delta. Both measure disagreement with fresh training on both tasks
  without the correction. Replaying the suffix from the checkpoint must match
  that reference exactly.
- `*_ns` records median elapsed time per row over eight edits on a Windows
  x64 CPU, CPython 3.10.11. Short timings are sensitive to clock resolution.
  `*_bytes` measures median compact JSON payload size for current state plus
  undo receipt, or checkpoint plus suffix for replay. It excludes runtime
  object overhead.

This fixture tests one outstanding correction with no later write to its
key. The explicit store has exact IDs and the retrieval log grows with
the stream. Transfer here means recognizing other views of a known key.
Writes change only example data or numeric weights. The evaluator controls
the schedule and withdrawal outside the models.

All models, code and generated data in this directory use the repository's
MIT OR Apache-2.0 license. No external datasets or weights are needed.
