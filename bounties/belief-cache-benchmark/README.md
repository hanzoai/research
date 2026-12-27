# When a nonempty evidence cache gives the wrong answer

A synthetic experiment for [Hanzo Research #6](https://github.com/hanzoai/research/issues/6). Standard-library Python 3.10+, no network, model weights or external data. Run in this directory.

```sh
python -m unittest -v
python benchmark.py
```

## A three-event counterexample

A room starts with camera +9, motion +8 and door −7. Positive evidence suggests occupancy. The strongest absolute score wins, with ties going to the first source in [trace.json](trace.json). Predict occupied only for a positive winner.

| Event | Retained candidates under refill-on-empty | Correct winner |
| --- | --- | --- |
| Initial state | camera +9, motion +8 | camera +9 |
| Withdraw camera | motion +8 | motion +8 |
| Add badge +3 | motion +8, badge +3 | motion +8 |
| Withdraw motion | badge +3 | **door −7** |

The cache never empties. One missed withdrawal consequence changes the room decision, its source and the occupied-room count of its zone.

## Experiment

Each of two tenants has the same room IDs. Every room has five source slots. A zone counts occupied rooms in a group of eight. A source's timestamp is its version within that tenant and room. Only strictly newer versions apply. Zero withdraws the observation and keeps its timestamp. Equal versions are assumed identical. A missing source supplies no evidence. If no evidence remains, report zero and no provenance. The last field of each event is a hand-written occupancy label withheld from the algorithms.

All methods retain the latest row per room. **full** rebuilds the entire graph after each accepted event. **local** scans just the affected row and updates the zone by a delta. **empty** keeps up to two candidates per room, merges each incoming observation with them and rescans the row only when none remain. **guard** also stores an upper bound on the magnitude of any omitted observation.

**Why the guard works.** A scan sets the bound to the third-largest magnitude or zero. On a local update, every omitted observation was either omitted previously or just evicted. The maximum of the old bound and any newly evicted magnitude therefore still bounds all omissions. Only trust a winner strictly above the bound. On equality, uncertainty or an empty cache, rescan that row. The first-place source and its timestamp are exact under this rule. The runner-up can be stale. A loose bound costs extra scans.

## Results

Each size replays the same 16 arrivals for 16 rooms in each tenant, giving 512 queries per method. These are repeated measurements of one stress case. They include reads after rejected arrivals. The graph grows by adding background rooms. Each query checks the touched room and its zone.

| Method | Correct vs labels | Decisions differing from full | Source/time differences | Zone count differences | Mean absolute score error |
| --- | ---: | ---: | ---: | ---: | ---: |
| full | 480/512 | 0 | 0 | 0 | 0 |
| local | 480/512 | 0 | 0 | 0 | 0 |
| empty | 352/512 | 128 | 128 | 156 | 2.75 |
| guard | 480/512 | 0 | 0 | 0 | 0 |

These counts held at all three sizes. Arrivals 3–6 expose the decision error, including one duplicate and one stale report. Counting only accepted updates gives 2 differences in 13 per room. At arrival 12 a noisy positive motion report beats a negative door report even though the room is empty. Exact recomputation therefore reaches 93.75% label accuracy.

| Rooms per tenant | full | local | empty | guard |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 28.0 | 1.1 | 1.2 | 1.4 |
| 128 | 255.5 | 1.1 | 1.3 | 1.4 |
| 1,024 | 2,146.35 | 1.1 | 1.3 | 1.6 |

Values are median microseconds per accepted update on one Windows x86-64 Intel CPU, CPython 3.12.5, single process. [results.csv](results.csv) includes p95 and memory. At 1,024 rooms per tenant, local retained 1,156.9 KiB and guard 1,334.3 KiB. **For five sources, simply scanning the affected room was the fastest exact option measured.** The benefit here comes from locality. This experiment does not establish a benefit from caching at larger fan-in.

## Measurement and limits

- Each CSV row uses a separate untimed replay with `tracemalloc` for retained Python allocations after the stream, excluding the prebuilt fixture. This measures neither peak memory nor process RSS.
- Time three fresh replays with `perf_counter_ns` around each update. Collect 1,248 accepted-update times. Queries, error counts and cache refills refer to one replay. Timings include Python overhead and can vary by machine.
- Tests cover JSON snapshot restoration at each event boundary, out-of-order withdrawals, duplicates, missing reports, tied magnitudes, tenant isolation, 1,728 short sequences and 3,000 seeded updates against an independent winner calculation. Snapshots are for local round trips with the same schema. No concurrency or storage engine is simulated.
- The graph is a fixed two-level aggregation above synthetic sensor readings. There is no real-world accuracy claim. All code, event values and labels here were generated by Codex for this contribution. License follows the repository, MIT OR Apache-2.0.
