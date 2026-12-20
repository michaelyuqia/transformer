import unittest
import numpy as np
from provenire import budget as b
from provenire.transfer import ORIGIN, LABEL


class BudgetTest(unittest.TestCase):
    def test_nested_distinct_inputs_no_leakage(self):
        base = b.build()
        for seed in b.SEEDS:
            ordered, test, groups = b.draw(base, seed)
            held = set(map(tuple, test[:, :3]))
            self.assertEqual(len(held), 32)
            self.assertTrue((test[:, 3] == ORIGIN).all())
            previous = set()
            for size in b.SIZES:
                train = ordered[:, :size // 8].reshape(size, 5)
                current = set(map(tuple, train))
                self.assertTrue(previous < current)
                previous = current
                inputs = set(map(tuple, train[:, :3]))
                self.assertEqual(len(inputs), size)
                self.assertFalse(inputs & held)
                np.testing.assert_array_equal(np.bincount(train[:, 0]), np.full(8, size // 8))
                a, c, r = [b.paired(train, groups, arm) for arm in b.ARMS]
                np.testing.assert_array_equal(a[:, 0], r[:, 0])
                np.testing.assert_array_equal(a[:, :, :4], c[:, :, :4])
                np.testing.assert_array_equal(a[:, 0], c[:, 0])
                self.assertTrue((a[:, 1, 4] >= LABEL).all())
                idx = b.schedule(seed, size)
                self.assertEqual(len(np.unique(idx)), size)
                np.testing.assert_array_equal(idx // (size // 8), b.schedule(seed, 96) // 12)

    def test_simple_predictor(self):
        _, test, _ = b.draw(b.build(), 41)
        self.assertAlmostEqual(b.count_loss(test[:0], test), np.log(2))
        expected = -(0.75 * np.log(49 / 66) + 0.25 * np.log(17 / 66))
        self.assertAlmostEqual(b.count_loss(test, test), expected)
