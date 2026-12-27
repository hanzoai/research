import itertools
import json
import unittest

from belief import Full, Reading, Tree, Window
from benchmark import fixture

GAP = Reading(0, "camera", None)
ONE = Reading(1, "camera", 1)
ZERO = Reading(1, "camera", 0)


class HistoryTest(unittest.TestCase):
    def test_order_is_event_time(self):
        for events, expected in (([ONE, ZERO], 0.375), ([ZERO, ONE], 0.625)):
            tree = Tree([GAP, GAP])
            tree.update(1, events[1])
            self.assertEqual(tree.update(0, events[0]), expected)

    def test_all_arrivals_with_duplicates_stale_readings_and_retraction(self):
        changes = [(0, ONE), (0, ONE), (1, ZERO), (0, Reading(2, "beam", None))]
        for order in itertools.permutations(changes):
            tree = Tree([GAP] * 3)
            for tick, reading in order:
                tree.update(tick, reading)
            self.assertEqual(tree.p, 0.25)
            self.assertEqual(tree.events[0], Reading(2, "beam", None))

    def test_restore_uses_the_latest_source_and_revision(self):
        events, edits, _ = fixture(131, 5)
        tree, full = Tree(events), Full(events)
        for i, edit in enumerate(edits):
            if i == 32:
                data = json.loads(json.dumps(tree.events))
                tree = Tree([Reading(*row) for row in data])
            self.assertAlmostEqual(tree.update(*edit), full.update(*edit), places=13)
            self.assertEqual(tree.events, full.events)

    def test_same_entity_in_two_tenants(self):
        histories = {(tenant, 7): Tree([GAP]) for tenant in ("A", "B")}
        histories["A", 7].update(0, ONE)
        self.assertEqual(histories["B", 7].update(0, ZERO), 0.25)
        self.assertEqual(histories["A", 7].p, 0.75)

    def test_missing_readings_do_not_wash_out_a_correction(self):
        events = [GAP] * 17
        self.assertEqual(Window(events).update(0, ZERO), 0.5)
        self.assertEqual(Tree(events).update(0, ZERO), 0.25)
        self.assertEqual(Window(events).update(1, ZERO), 0.25)

    def test_invalid_tick_cannot_overwrite_last_slot(self):
        with self.assertRaises(IndexError):
            Tree([GAP]).update(-1, ONE)
