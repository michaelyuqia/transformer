import unittest
import numpy as np
from provenire.geometry import ANGLES, DEPTHS, ROOT, patch, measure
from provenire.experiment import ID, ARMS, build, prompt, run


class ReliefTests(unittest.TestCase):
    def test_geometry(self):
        for angle in ANGLES:
            for depth in DEPTHS:
                for wavy in (False, True):
                    cloud = patch(wavy, depth, angle)
                    self.assertEqual(cloud.shape, (1681, 3))
                    self.assertEqual(
                        measure(cloud), ("wavy" if wavy else "straight", depth, angle)
                    )
        for name in ("straight", "wavy"):
            self.assertEqual(
                measure(np.loadtxt(ROOT / (name + ".ply"), skiprows=8)), (name, 1.0, 45)
            )

    def test_split(self):
        train, test = build()
        self.assertEqual((len(train), len(test)), (384, 128))
        self.assertFalse(set(map(tuple, train[:, :3])) & set(map(tuple, test[:, :3])))
        for i in range(3):
            self.assertEqual(set(train[:, i]), set(test[:, i]))

    def test_controls(self):
        for data in build():
            for key in np.unique(data[:, :3], axis=0):
                rows = data[(data[:, :3] == key).all(1)]
                self.assertEqual(len(rows), 16)
                self.assertEqual(sum(rows[:, 5] == ID["intentional"] + key[0]), 12)
                self.assertEqual(
                    sum(rows[:, 3] - ID["visible"] == rows[:, 5] - ID["intentional"]),
                    14,
                )
                np.testing.assert_array_equal(np.sort(rows[:, 3]), np.sort(rows[:, 4]))
                for y in np.unique(rows[:, 5]):
                    self.assertEqual(
                        np.mean(rows[rows[:, 5] == y, 4] == ID["visible"]),
                        np.mean(rows[:, 4] == ID["visible"]),
                    )
            for arm in ARMS:
                x = prompt(data, arm)
                self.assertFalse(np.isin(x, data[:, -1]).any())
                np.testing.assert_array_equal(x[:, :3], data[:, :3])
                self.assertTrue(np.all(x[:, 4] == ID["origin?"]))

    def test_identical_initial_masked_results(self):
        train, test = build()
        baseline = next(run(train, test, 0, "scan"))[-2:]
        for arm in ARMS:
            self.assertEqual(next(run(train, test, 0, arm))[-2:], baseline)
