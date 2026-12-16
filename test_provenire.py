import unittest
import numpy as np
from provenire.experiment import ARMS, ID, ISSUES, TEAMS, dataset, run


class HotelTests(unittest.TestCase):
    def test_no_route_leakage(self):
        for split in [0, 1]:
            routes, tags, test = dataset("useful", split)
            self.assertEqual((len(routes), len(tags), len(test)), (32, 32, 16))
            self.assertFalse(set(routes[:, 3]) & set(test[:, 3]))
            self.assertTrue(set(test[:, 3]) <= set(tags[:, 3]))
            self.assertFalse(
                set(map(tuple, tags[:, :4])) & set(map(tuple, test[:, :4]))
            )
            self.assertFalse(
                np.isin(test[:, :-1], [ID[k] for k in list(ISSUES) + TEAMS]).any()
            )
            self.assertEqual(sum(test[:, -1] == ID["housekeeping"]), 8)

    def test_matched_labels(self):
        for split in (0, 1):
            for flip in (True, False):
                a = dataset("useful", split, flip)
                b = dataset("unrelated", split, flip)
                for i in (0, 2):
                    np.testing.assert_array_equal(a[i], b[i])
                np.testing.assert_array_equal(a[1][:, :-1], b[1][:, :-1])
                for label in ISSUES:
                    for group in (a, b):
                        words = set(group[1][group[1][:, -1] == ID[label], 3])
                        self.assertEqual(len(words), 4)
                        for rows in (group[0], group[2]):
                            selected = rows[np.isin(rows[:, 3], list(words))]
                            self.assertEqual(len(set(selected[:, 3])), 2)
                            self.assertEqual(
                                len(set(selected[:, -1])), 1 if group is a else 2
                            )

    def test_flips_and_seeds(self):
        for arm in ARMS:
            if arm != "routing_only":
                self.assertTrue(
                    np.all(dataset(arm, 0)[1][:, -1] != dataset(arm, 0, True)[1][:, -1])
                )
            self.assertEqual(next(run(0, 0, arm))[5:9], next(run(0, 0, "useful"))[5:9])
        self.assertEqual(
            set(dataset("useful", 0)[0][:, 3]), set(dataset("useful", 1)[2][:, 3])
        )

    def test_example(self):
        def row(text):
            return [ID[w] for w in text.split()]

        routes, tags, test = dataset("useful", 0)
        self.assertIn(
            row("the sink is dirty department? housekeeping"), routes.tolist()
        )
        self.assertIn(row("the sink is grimy issue? dirt"), tags.tolist())
        self.assertIn(
            row("the bathtub is grimy department? housekeeping"), test.tolist()
        )
