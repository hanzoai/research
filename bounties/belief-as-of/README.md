# Which platform could the board show at 08:01?

An operator reports platform 2 at 08:00. At 08:03 the operator corrects it to
platform 4, effective from 08:00. A passenger who asks at 08:01 can be told
platform 2 on the evidence available then. A later investigation of the same
minute can legitimately find platform 4.

This small synthetic benchmark for
[issue 6](https://github.com/hanzoai/research/issues/6) scores both questions.
In the largest fixture, using the final record for every answer gets all 1,792
platforms right against that record. It agrees with the original cutoff only
1,125 times. In **435** of those matches, the platform looks right but the
system cites a report that had yet to arrive.

## Reproduce

Run these commands from this directory with Python 3.11 or newer.
The benchmark uses only the standard library.

```sh
python -B -m unittest -v
python -B benchmark.py > rerun.csv
```

The [raw CSV](results.csv) has three trials per method and graph size.
The seed fixes the synthetic traces. Each trial uses a fresh store and the
same input order. Timings and Python object sizes depend on the machine.

## Two independent cutoffs

In `asof.py`, a question specifies the tenant, board, service time and number
of messages received. The reference replays the prefix and ignores reports
effective after the requested service time. Newer effective times win. At the
same effective time a dispatcher outranks a camera. Within a source slot,
higher revisions win. A repeat of the same revision keeps its first arrival.

The fixture generator in `benchmark.py` constructs two tenants that reuse
train IDs. Each board shows four departures. Two sources feed each departure.
One report updates one cell's source history. A board read assembles four
cells. The fixture includes missing camera observations, conflicting platforms,
advance announcements, backdated corrections, stale revisions, duplicate
deliveries and revisions that reaffirm a platform. Each of seven rounds
records a cutoff for two service times. All historical questions are asked
after ingestion to expose accidental use of later data.

- **replay** rescans the raw journal prefix on each query.
- **latest** uses the final index for every arrival cutoff, still respecting
  the requested effective time. It deliberately gives the evaluator hindsight.
- **last1**, **last2** and **last4** retain up to that many winning revisions
  per tenant, train, effective time and source. They also retain the first
  arrival of each slot. If the winning slot existed at the cutoff but its
  eligible history was discarded, the index returns a gap. It cannot silently
  substitute the lower-priority camera reading.
- **all** keeps every revision that became a source winner on arrival.

## Reading one run

Windows x64, Core i7-12700H, CPython 3.11.9. Seed 20261229, 128 trains,
862 messages and 448 four-cell board reads. Counts cover 1,792 cells per
trial.

| Method | At cutoff | Same report | Both absent | Final | Future | Matched future | Gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| replay | 1792 | 1748 | 44 | 1125 | 0 | 0 | 0 |
| latest | 1125 | 690 | 0 | 1792 | 1102 | 435 | 0 |
| last1 | 946 | 902 | 44 | 813 | 0 | 0 | 846 |
| last2 | 1260 | 1216 | 44 | 923 | 0 | 0 | 532 |
| last4 | 1792 | 1748 | 44 | 1125 | 0 | 0 | 0 |
| all | 1792 | 1748 | 44 | 1125 | 0 | 0 | 0 |

`at_cut` and `final` count platform agreement with the prefix and completed
journal respectively. A genuine absence can match. A history gap always
counts against agreement.

- In the CSV, `witness` counts exact agreement on the state of a cell,
  including cases where neither side has seen a report (`both_absent`).
  **Same report** subtracts those cases. It requires the same platform,
  source, effective time, revision and first arrival.
- `future` counts answers citing a report received after the cutoff.
  `matched_future` counts these directly when the platform also matches.
  A stale report can give the right platform too, so subtracting witness
  matches from platform matches would be ambiguous.

The final index agrees with the historical board in 1,125 cells. Of these,
690 cite the same report and 435 cite a later one. The replay gets all
1,792 states right, including 44 where no report had arrived.

The table below gives median per-trial p95 latency and median retained
state size across three trials.

| Method | Update µs | Board µs | State bytes |
| --- | ---: | ---: | ---: |
| replay | 0.2 | 105.8 | 74543 |
| latest | 0.9 | 15.0 | 135944 |
| last1 | 0.8 | 9.6 | 135944 |
| last2 | 1.1 | 10.5 | 147272 |
| last4 | 0.8 | 10.0 | 159316 |
| all | 0.8 | 15.9 | 159332 |

On this workload, keeping a full index reduced board-read latency at the
cost of more resident state and slower updates than appending to a journal.

## Limits

This measures agreement with a declared rule over fictional reports. It
cannot say which train arrived in the real world. Four versions suffice here
because the generator admits at most four successive winners per slot. A test
adds a fifth to exercise eviction. Bounding revision depth still leaves the
number of slots unbounded.

Times use `perf_counter_ns` around each operation, including timer overhead.
The p95 is the nearest-rank sample. State bytes sum `sys.getsizeof` over the
store and reachable fields and containers, counting shared objects once.
This excludes interpreter and allocator overhead outside those objects.
No device I/O, live service or model inference is measured. The JSON restart
test covers application state, without simulating a crash during a disk write.

All fixtures are generated by the included code. The benchmark follows
the repository's [MIT OR Apache-2.0](../../LICENSE) licensing.
