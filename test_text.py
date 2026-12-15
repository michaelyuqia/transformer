import unittest
import numpy as np
from model import initialize, forward, loss_and_grad
from train_text import VOCAB, corpus, encode, T, windows
from benchmark import decode


class TextTests(unittest.TestCase):
    def test_validation_only_character(self):
        train, valid = corpus()
        training_vocab = {VOCAB[i] for i in train}
        unseen = {VOCAB[i] for i in valid} - training_vocab
        self.assertEqual(unseen, {"K"})
        self.assertEqual(encode("K")[0], valid[3948])

    def test_windows_stop_at_split(self):
        train, valid = corpus()
        x, y = windows(train, np.array([0, len(train) - T - 1]))
        np.testing.assert_array_equal(x[:, 1:], y[:, :-1])
        self.assertEqual(y[-1, -1], train[-1])
        self.assertEqual(len(valid), 4262)

    def test_repeated_tokens_and_partial_context(self):
        p = initialize(4, 6, 5)
        x = np.array([[1, 1, 2], [1, 2, 1]])
        y = np.array([[1, 2, 0], [2, 1, 3]])
        gradients = loss_and_grad(p, x, y, True)
        np.testing.assert_array_equal(gradients["P"][3:], 0)
        # Check every scalar on a small model, including repeated token IDs.
        for name, w in p.items():
            for index in np.ndindex(w.shape):
                old = w[index]
                w[index] = old + 1e-5
                plus = loss_and_grad(p, x, y)[0]
                w[index] = old - 1e-5
                minus = loss_and_grad(p, x, y)[0]
                w[index] = old
                self.assertAlmostEqual(
                    (plus - minus) / 2e-5, gradients[name][index], places=6
                )

    def test_cache_at_limit(self):
        p = initialize(len(VOCAB), T, 16)
        prompt = corpus()[1][: T - 15][None, :]
        ids, a, _ = decode(p, prompt, 16, False)
        other, b, size = decode(p, prompt, 16, True)
        np.testing.assert_array_equal(ids, other)
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
        self.assertEqual(size, 2 * T * 16 * 8)
        with self.assertRaises(ValueError):
            forward(p, ids)
