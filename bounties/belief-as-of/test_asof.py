# SPDX-License-Identifier: MIT OR Apache-2.0
import itertools
import unittest

from asof import GAP, WIDTH, Evidence, History, Replay, Report
from benchmark import grade, runs, trace


def fill(store, events):
    for event in events:
        store.add(event)
    return store


A = Report(tenant=0, train=0, effective=480, source=1, revision=1, platform=2)
B = A._replace(revision=2, platform=4)
CAM = A._replace(source=0, platform=1)


class TestCutoffs(unittest.TestCase):
    def test_earlier_announcement_and_later_correction(self):
        then = Evidence(2, 1, 480, 1, 1)
        now = Evidence(4, 1, 480, 2, 2)
        for store in (Replay(), History()):
            fill(store, [A, B])
            self.assertIsNone(store.board(0, 0, 479, 2)[0])
            self.assertIsNone(store.board(0, 0, 481, 0)[0])
            self.assertEqual(store.board(0, 0, 481, 1)[0], then)
            self.assertEqual(store.board(0, 0, 481, 2)[0], now)
        leaked = fill(History(1, hindsight=True), [A, B]).board(0, 0, 481, 1)
        scores = grade(leaked[:1], [then], [now], [1])
        self.assertEqual(
            scores,
            {
                "cells": 1,
                "at_cut": 0,
                "witness": 0,
                "both_absent": 0,
                "final": 1,
                "future": 1,
                "matched_future": 0,
                "gaps": 0,
            },
        )

    def test_correct_value_with_an_impossible_witness(self):
        store = fill(Replay(), [A, A._replace(revision=2)])
        a, b = [store.board(0, 0, 480, end)[:1] for end in (1, 2)]
        scores = grade(b, a, b, [1])
        self.assertEqual(
            (scores["at_cut"], scores["witness"], scores["future"]), (1, 0, 1)
        )

    def test_no_fallback_to_camera_if_dispatch_history_was_evicted(self):
        h = fill(History(1), [CAM, A, B])
        self.assertIsNone(h.board(0, 0, 480, 0)[0])
        self.assertEqual(h.board(0, 0, 480, 1)[0].platform, 1)
        self.assertEqual(h.board(0, 0, 480, 2)[0], GAP)
        self.assertEqual(h.board(0, 0, 480, 3)[0].platform, 4)

    def test_smaller_revisions_and_delayed_duplicates_cannot_reset_arrival(self):
        future = CAM._replace(effective=490)
        for store in (Replay(), History(1), History()):
            fill(store, [B, A, future, B])
            self.assertEqual(store.board(0, 0, 489, 4)[0], Evidence(4, 1, 480, 2, 1))
            self.assertEqual(store.board(0, 0, 490, 4)[0], Evidence(1, 0, 490, 1, 3))

    def test_tenants_trains_and_boards(self):
        more = [B._replace(tenant=1), B._replace(train=2), B._replace(train=WIDTH)]
        h = fill(History(1), [A, *more])
        first = h.board(0, 0, 480, 4)
        self.assertEqual(first[0].platform, 2)
        self.assertEqual(first[2].arrival, 3)
        self.assertEqual(h.board(1, 0, 480, 4)[0].arrival, 2)
        self.assertEqual(h.board(0, 1, 480, 4)[0].arrival, 4)
        self.assertEqual(h.board(1, 1, 480, 4), [None] * WIDTH)

    def test_restart_at_every_boundary_preserves_answers_and_gaps(self):
        stream = [
            CAM,
            A,
            B,
            CAM,
            B,
            A,
            CAM._replace(effective=510),
            B._replace(tenant=1),
        ]
        for k in (1, 2, None):
            baseline = fill(History(k), stream)
            for i in range(len(stream) + 1):
                h = History.restore(fill(History(k), stream[:i]).snapshot())
                fill(h, stream[i:])
                self.assertEqual(h.snapshot(), baseline.snapshot())
                for end in range(len(stream) + 1):
                    self.assertEqual(
                        h.board(0, 0, 510, end), baseline.board(0, 0, 510, end)
                    )

    def test_appending_future_evidence_cannot_rewrite_a_historical_query(self):
        for kind in (Replay, History):
            store = fill(kind(), [A, CAM])
            answer = store.board(0, 0, 480, 2)
            for event in (B, B, A, B._replace(effective=520), CAM):
                store.add(event)
                self.assertEqual(store.board(0, 0, 480, 2), answer)
            for cutoff in (-1, 1.5, 8):
                with self.assertRaises(ValueError):
                    store.board(0, 0, 480, cutoff)

    def test_every_four_report_sequence(self):
        choices = [A, B, CAM, CAM._replace(effective=490), A._replace(tenant=1)]
        for stream in itertools.product(choices, repeat=4):
            full, exact, short = [
                fill(s, stream) for s in (Replay(), History(), History(1))
            ]
            for t, when, end in itertools.product((0, 1), (480, 490), range(5)):
                truth = full.board(t, 0, when, end)
                self.assertEqual(exact.board(t, 0, when, end), truth)
                kept = short.board(t, 0, when, end)
                if kept[0] != GAP:
                    self.assertEqual(kept, truth)

    def test_equal_cells_are_scored_even_if_the_index_abstains(self):
        then = [Evidence(2, 1, 480, 1, 1), None]
        scores = grade([GAP, None], then, then, [1, 1])
        self.assertEqual(
            scores,
            {
                "cells": 2,
                "at_cut": 1,
                "witness": 1,
                "both_absent": 1,
                "final": 1,
                "future": 0,
                "matched_future": 0,
                "gaps": 1,
            },
        )
        with self.assertRaises(ValueError):
            grade([GAP], then, then, [1, 1])

    def test_older_and_future_reports_can_both_match_the_platform(self):
        old = Evidence(2, 1, 480, 2, 2)
        stale = old._replace(revision=1, arrival=1)
        later = old._replace(revision=3, arrival=3)
        different = later._replace(platform=4)
        rows = [stale, later, different, None, old]
        truth = [old, old, old, None, old]
        scores = grade(rows, truth, truth, [2] * len(rows))
        self.assertEqual(scores["at_cut"], 4)
        self.assertEqual(scores["witness"], 2)
        self.assertEqual(scores["both_absent"], 1)
        self.assertEqual(scores["future"], 2)
        self.assertEqual(scores["matched_future"], 1)

    def test_trial_scores_cover_all_cells_and_methods(self):
        results = list(runs(1, repeats=1))
        self.assertEqual(len(results), 6)
        by_name = {row["method"]: row for row in results}
        self.assertEqual(
            set(by_name), {"replay", "latest", "last1", "last2", "last4", "all"}
        )
        for name, row in by_name.items():
            self.assertEqual(row["cells"], 2 * WIDTH * 7 * 2)
            if name == "latest":
                self.assertEqual(row["final"], row["cells"])
                self.assertGreater(row["matched_future"], 0)
                self.assertLess(row["matched_future"], row["future"])
                self.assertEqual(row["both_absent"], 0)
            else:
                self.assertEqual(row["future"], 0)
                self.assertEqual(row["matched_future"], 0)
                self.assertEqual(row["witness"] + row["gaps"], row["cells"])
                self.assertEqual(row["both_absent"], by_name["replay"]["both_absent"])

    def test_seeded_streams_and_depth_bound(self):
        for seed in (0, 73, 87, 10001):
            stream, questions = trace(3, seed)
            full, h = fill(Replay(), stream), fill(History(4), stream)
            for query in questions:
                self.assertEqual(full.board(*query), h.board(*query))
        fifth = fill(History(4), [A._replace(revision=i) for i in range(1, 6)])
        self.assertEqual(fifth.board(0, 0, 480, 1)[0], GAP)
        with self.assertRaises(ValueError):
            History(0)


if __name__ == "__main__":
    unittest.main()
