import unittest
import numpy as np
import lab


class TransformerTests(unittest.TestCase):
    def test_targets(self):
        x, y = lab.batch(lab.train)
        self.assertEqual(x.shape, (12, 10))
        np.testing.assert_array_equal(x[:, 1:], y[:, :-1])
        self.assertFalse(set(map(tuple, lab.train)) & set(map(tuple, lab.test)))

    def test_gradients_and_mask(self):
        lab.checks()

    def test_all_prefixes(self):
        x, _ = lab.batch(lab.test)
        logits, _, saved = lab.forward(x)
        attention = saved[4]
        np.testing.assert_allclose(attention.sum(-1), 1)
        np.testing.assert_array_equal(np.triu(attention, 1), 0)
        for length in range(1, lab.T + 1):
            prefix = lab.forward(x[:, :length])[0]
            np.testing.assert_allclose(prefix, logits[:, :length], atol=1e-12)

    def test_one_step(self):
        initial = {k: w.copy() for k, w in lab.p.items()}
        try:
            before = lab.objective(lab.train)[0]
            lab.update(lab.objective(lab.train, True))
            self.assertLess(lab.objective(lab.train)[0], before)
        finally:
            lab.p.update(initial)

    def test_cache(self):
        for length in (1, 3, 8):
            prompt = lab.test[:, :length]
            a, x = lab.decode(prompt, False)
            b, y = lab.decode(prompt, True)
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
            np.testing.assert_array_equal(x, y)


if __name__ == "__main__":
    unittest.main()
