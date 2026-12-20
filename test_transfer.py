import unittest
import numpy as np
from provenire import transfer as t


class TransferChecks(unittest.TestCase):
    def test_matching_and_balance(self):
        base = t.build()
        for seed in range(20, 40):
            train, test, groups = t.dataset(base, seed)
            self.assertEqual((train.shape, test.shape), ((1536, 5), (512, 5)))
            self.assertFalse(set(map(tuple, train[:, :3])) & set(map(tuple, test[:, :3])))
            a, b, c = [t.paired(train, groups, arm) for arm in t.ARMS]
            np.testing.assert_array_equal(a[:, 0], b[:, 0])
            np.testing.assert_array_equal(a[:, 1, :4], b[:, 1, :4])
            np.testing.assert_array_equal(c[:, 0], c[:, 1])
            np.testing.assert_array_equal(c[:, 0], a[:, 0])
            self.assertTrue((test[:, :3] < t.ORIGIN).all())
            self.assertTrue((test[:, 3] == t.ORIGIN).all())
            for label in (t.LABEL, t.LABEL + 1):
                mask = groups["shape"] == label
                self.assertEqual(mask.sum(), 4)
                self.assertEqual((groups["control"][mask] == label).sum(), 2)
            for rows in (train, test):
                for i in range(8):
                    frac = (rows[rows[:, 0] == i, 4] == t.FIRST).mean()
                    majority = (groups["shape"][i] - t.LABEL) ^ (seed % 2)
                    self.assertEqual(frac, 0.75 if majority == 0 else 0.25)

    def test_scoring_matches_direct_forward(self):
        _, test, groups = t.dataset(t.build(), 20)
        p = t.initialize(len(t.WORDS), 4, 32, 20)
        x, inv = np.unique(test[:, :4], axis=0, return_inverse=True)
        y = np.stack([test[inv.reshape(-1) == i, 4] for i in range(len(x))])
        counts = (y[:, :, None] == [t.FIRST, t.FIRST + 1]).sum(1)
        scores = t.evaluate(p, x, y, counts, groups, "shape")
        logits = t.forward(p, test[:, :4])[0][:, -1]
        actual = test[:, 4]
        prob = t.softmax(logits)
        true = prob[np.arange(len(test)), actual]
        mass = prob[:, t.FIRST:t.FIRST + 2].sum(1)
        np.testing.assert_allclose(scores[:4], [
            -np.log(true).mean(), (logits.argmax(1) == actual).mean(),
            mass.mean(), -np.log(true / mass).mean()
        ])
