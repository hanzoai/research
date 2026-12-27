import unittest
from dataclasses import replace

from benchmark import fit, predict, trial
from learn import DIM, METHODS, PAIRS, empty, tasks, undo, write


class RollbackTest(unittest.TestCase):
    def test_splits(self):
        a, b = tasks(3)
        self.assertEqual((a, b), tuple(tasks(3)))
        self.assertTrue({r[0].key for r in a}.isdisjoint(r[0].key for r in b))
        rows = a + b
        self.assertEqual(len({e.x for row in rows for e in row}), 6 * PAIRS)
        for row in rows:
            self.assertEqual(len({(e.key, e.label) for e in row}), 1)

    def test_immediate_undo(self):
        a, _ = tasks(0)
        for method in METHODS:
            with self.subTest(method=method):
                prefix = fit(method, empty(method), [r[0] for r in a])
                old = a[0][0]
                edited, receipt = write(method, prefix, replace(old, label=-old.label))
                restored = undo(method, edited, receipt)
                if method in ("fast", "adapt"):
                    for i in range(DIM):
                        self.assertAlmostEqual(prefix[i], restored[i])
                else:
                    self.assertEqual(prefix, restored)

    def test_undo_after_learning_another_task(self):
        a, b = tasks(0)
        for method in ("memory", "retrieval", "fast"):
            with self.subTest(method=method):
                run = trial(method, a, b, 0)
                self.assertEqual((run["undo_old"], run["undo_new"]), (0, 0))
                self.assertGreater(run["reset_new"], 0)

    def test_later_gradient_depends_on_the_withdrawn_write(self):
        a, b = tasks(0)
        run = trial("adapt", a, b, 0)
        self.assertEqual(run["corrected"], 2)
        self.assertEqual(run["undo_old"], 0)
        self.assertGreater(run["undo_new"], 0)

    def test_no_key_or_label_leakage_in_the_frozen_control(self):
        q = tasks(1)[0][0][1]
        alternate = replace(q, key=99, label=-q.label)
        state = fit("frozen", empty("frozen"), [q, alternate])
        self.assertEqual(state, ())
        self.assertEqual(predict("frozen", state, [q]), predict("frozen", state, [alternate]))


if __name__ == "__main__":
    unittest.main()
