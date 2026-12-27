# SPDX-License-Identifier: MIT OR Apache-2.0
import itertools
import random
import unittest

from belief import Graph, MODES, SOURCES, TRACE, ZONE


class BeliefTest(unittest.TestCase):
    def test_nonempty_is_not_sufficient(self):
        for mode in MODES:
            g = Graph(8, mode)
            for event in TRACE["events"][:2]:
                g.apply(0, 0, *event[:3])
            g = Graph.restore(g.checkpoint())
            g.apply(0, 0, "motion", 5, 0)
            wrong = mode == "empty"
            self.assertEqual(g.views[0], [3, "badge", 2] if wrong else [-7, "door", 0])
            self.assertEqual(g.zones, [8 if wrong else 7, 8])

    def test_tombstones_and_tenants(self):
        for mode in MODES:
            g = Graph(8, mode)
            self.assertTrue(g.apply(0, 0, "camera", 4, 0))
            g = Graph.restore(g.checkpoint())
            before = g.checkpoint()
            self.assertFalse(g.apply(0, 0, "camera", 4, 0))
            self.assertFalse(g.apply(0, 0, "camera", 2, 9))
            self.assertEqual(g.checkpoint(), before)
            self.assertTrue(g.apply(1, 0, "camera", 2, -9))
            self.assertEqual(g.views[8], [-9, "camera", 2])
            self.assertEqual(g.views[0], [8, "motion", 0])
            self.assertEqual(g.zones, [8, 7])
            for args in ((0, 8), (1, -1), (2, 0)):
                with self.assertRaises(ValueError):
                    g.apply(*args, "desk", 1, 3)

    def test_ties_and_absence(self):
        g = Graph(8, "guard")
        for event in TRACE["events"][:6]:
            g.apply(0, 0, *event[:3])
        self.assertEqual(g.views[0], [-7, "door", 0])
        for event in TRACE["events"][6:10]:
            g.apply(0, 0, *event[:3])
        self.assertEqual(g.views[0], [0, None, None])

    def test_equality_requires_refill_even_if_sign_agrees(self):
        g = Graph(8, "guard")
        g.apply(0, 0, "camera", 1, 0)
        g.apply(0, 0, "desk", 2, -7)
        g.apply(0, 0, "motion", 3, 0)
        self.assertEqual(g.views[0], [-7, "door", 0])

    def test_trace_summary(self):
        for mode in MODES:
            g = Graph(8, mode)
            hits = accepted = 0
            for source, tick, value, label in TRACE["events"]:
                accepted += g.apply(0, 1, source, tick, value)
                hits += (g.views[1][0] > 0) == label
            self.assertEqual(accepted, 13)
            self.assertEqual(hits, 11 if mode == "empty" else 15)

    def test_restart_at_every_cut(self):
        for mode in MODES:
            g = Graph(8, mode)
            for event in TRACE["events"]:
                resumed = Graph.restore(g.checkpoint())
                for copy in (resumed, g):
                    copy.apply(1, 2, *event[:3])
                self.assertEqual(vars(g), vars(resumed))

    def test_independent_oracle(self):
        # This check uses neither the production ranking nor its belief helper.
        rng = random.Random(3606)
        g = Graph(16, "guard")
        for step in range(3000):
            i = rng.randrange(32)
            g.apply(i // 16, i % 16, rng.choice(SOURCES),
                    step + rng.randint(-200, 200), rng.randint(-9, 9))
            if step % 251 == 0:
                g = Graph.restore(g.checkpoint())
            row = g.rows[i]
            best = max(range(len(row)), key=lambda s: abs(row[s][1]))
            timestamp, score = row[best]
            expected = [score, SOURCES[best], timestamp] if score else [0, None, None]
            self.assertEqual(g.views[i], expected)
            counts = [sum(v[0] > 0 for v in g.views[j:j + ZONE])
                      for j in range(0, len(g.rows), ZONE)]
            self.assertEqual(g.zones, counts)
            for s, (_, value) in enumerate(row):
                if s not in g.cache[i]:
                    self.assertLessEqual(abs(value), g.bound[i])

    def test_all_short_streams(self):
        # Include ties, insertions and withdrawals at every position.
        actions = list(itertools.product(SOURCES[:4], (-7, 0, 3)))
        for sequence in itertools.product(actions, repeat=3):
            exact, guarded = Graph(8, "full"), Graph(8, "guard")
            for tick, (source, value) in enumerate(sequence, start=1):
                for g in (exact, guarded):
                    g.apply(0, 1, source, tick, value)
                self.assertEqual(guarded.views, exact.views)
                self.assertEqual(guarded.zones, exact.zones)
