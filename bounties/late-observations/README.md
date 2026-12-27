# Late observations (#6)

How much history has to be replayed when a sensor corrects an old reading?
Here a camera and a beam sensor estimate whether a room is occupied. A reading
updates the estimate as `p <- (1 - gain) * p + gain * value`, starting at 0.5.
The camera has gain 0.5 and the beam sensor 0.25. Missing readings are identity
updates. Revisions replace the original observation at its event time.

- **Full** replays the history after every change.
- **Window** freezes the prefix and replays the last 16 slots. It records older
  corrections for provenance but ignores their effect on the prediction.
- **Tree** stores an affine map per interval. If the left child has map
  `a*x+b` and the right child has `c*x+d`, the parent has `(c*a)*x+c*b+d`.
  Updating one leaf only changes its ancestors. A query reads the root.

## Reproduce

From this directory, with Python 3.10+ and its standard library:

```sh
python -m unittest
python benchmark.py > run.csv
```

`fixture(size, seed)` generates all data locally. A latent bit flips with
probability 0.025 per slot. The two sources alternate. Each reports with
probability 1/8 and flips its reading with probability 0.15. Each of the last
64 slots then receives a revision in shuffled order. The revision supplies
the true reading with probability 1/4 and marks the slot missing otherwise.

After each revision, predict the final state using a threshold of 0.5.
Each CSV row covers 64 predictions. `correct` uses the latent bit as ground
truth. `disagreements`, mean absolute error and maximum error use full replay
as the reference. Measurements within one history are correlated.

## Sample run

[Raw results](results.csv) from CPython 3.12.16 on Windows x64. Each row here
combines seeds 0 through 15. Times are medians of the per-seed median and p95
in microseconds, including revision checks and prediction. Memory is median
retained Python allocation in bytes at construction, measured with tracemalloc
before timing. It excludes the shared input readings. All methods keep the
latest revision, source and value for each slot.

| Slots | Method | Correct / 1024 | Disagree | MAE | Median us | p95 us | Bytes |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 128 | Full | 938 | 0 | 0 | 5.9 | 6.15 | 1420 |
| 128 | Window | 935 | 3 | 0.0435 | 0.3 | 1.30 | 1556 |
| 128 | Tree | 938 | 0 | <1e-15 | 1.4 | 1.87 | 18648 |
| 1024 | Full | 714 | 0 | 0 | 39.38 | 45.64 | 8444 |
| 1024 | Window | 702 | 12 | 0.0514 | 0.3 | 1.39 | 8612 |
| 1024 | Tree | 714 | 0 | <1e-15 | 2.0 | 2.59 | 145280 |
| 8192 | Full | 736 | 0 | 0 | 278.03 | 384.70 | 65768 |
| 8192 | Window | 775 | 65 | 0.0583 | 0.3 | 1.24 | 65952 |
| 8192 | Tree | 736 | 0 | <1e-15 | 2.6 | 3.82 | 1156376 |

The window ignores 48 of 64 revisions, explaining its low median. It even
gets more labels right at 8192 slots. A closer match to full replay measures
fidelity to the update rule, which can itself make wrong predictions.

This fixture covers a fixed horizon and a single entity per run. The tests
also rebuild the tree from serialized readings and exercise separate tenant
histories, conflicting signals, retractions, duplicates and stale revisions.
The composition shortcut applies to affine updates. Runtime and allocation
figures depend on the machine and Python version.

Code and synthetic fixtures use the repository's MIT OR Apache-2.0 license.
