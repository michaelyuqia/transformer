import unittest
import numpy as np
from provenire.experiment import dataset, ID, FAMILIES, TECH, run


class AnnotationTests(unittest.TestCase):
    def test_balanced_and_matched(self):
        for a, b in zip(dataset("aligned"), dataset("unrelated")):
            np.testing.assert_array_equal(a[:, 0], b[:, 0])
            np.testing.assert_array_equal(a[:, 1, :-1], b[:, 1, :-1])
            for data in (a, b):
                np.testing.assert_array_equal(data[:, 0, :2], data[:, 1, :2])
                self.assertFalse(
                    np.isin(data[:, 0, :3], [ID[c] for c in TECH + FAMILIES]).any()
                )
                for f in range(4):
                    labels = data[data[:, 0, 0] == f, 1, -1]
                    self.assertEqual(sum(labels == ID["building"]), len(labels) // 2)
            for t in TECH:
                idx = a[:, 0, -1] == ID[t]
                self.assertEqual(len(set(a[idx, 1, -1])), 1)
                self.assertEqual(sum(b[idx, 1, -1] == ID["building"]), sum(idx) // 2)

    def test_split(self):
        train, held = dataset("aligned")
        pairs = lambda rows: set(map(tuple, rows[:, 0, :2]))
        self.assertEqual((len(pairs(train)), len(pairs(held))), (48, 16))
        self.assertFalse(pairs(train) & pairs(held))
        self.assertEqual(set(train[:, 0, 1]), set(held[:, 0, 1]))

    def test_starting_predictions_match(self):
        baseline = next(run(0, "aligned"))[3:9]
        for arm in ["unrelated", "repeat", "aligned_flip", "unrelated_flip"]:
            np.testing.assert_allclose(next(run(0, arm))[3:9], baseline)
