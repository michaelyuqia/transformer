import unittest
import numpy as np
from model import initialize, loss_and_grad
from provenire import mechanism as m


class MaskChecks(unittest.TestCase):
    def setUp(self):
        pool, _, groups = m.draw(m.build(), 64)
        train = pool[:, :6].reshape(48, 5)
        self.arms = {a: m.intervention(train, groups, a) for a in m.ARMS}
        self.p = initialize(len(m.WORDS), 4, 32, 64)

    def test_interventions(self):
        (r, ones), (h, mask), (q, mq), (c, wc), (s, ws) = self.arms.values()
        np.testing.assert_array_equal(r, h)
        np.testing.assert_array_equal(mask, mq)
        np.testing.assert_array_equal(ones, wc)
        np.testing.assert_array_equal(wc, ws)
        np.testing.assert_array_equal(q[:, 0], h[:, 0])
        np.testing.assert_array_equal(q[:, 1, [0, 1, 2, 4]], h[:, 1, [0, 1, 2, 4]])
        np.testing.assert_array_equal(q[:, :, :4], c[:, :, :4])
        np.testing.assert_array_equal(c[:, :, :4], s[:, :, :4])
        self.assertEqual(mask.sum(), 112)
        self.assertTrue((mask[1::2, -1] == 0).all())

    def test_gradient_and_scale(self):
        data, mask = self.arms["half"]
        batch = data[:16].reshape(32, 5)
        x, y = batch[:, :-1], batch[:, 1:]
        g = loss_and_grad(self.p, x, y, True, weights=mask)
        original = loss_and_grad(self.p, x, y, True)
        full = loss_and_grad(self.p, x, y, True, weights=np.ones_like(mask))
        prefix = loss_and_grad(self.p, x[::2, :-1], y[::2, :-1], True)
        altered = y.copy()
        altered[1::2, -1] = 0
        same = loss_and_grad(self.p, x, altered, True, weights=mask)
        for k, w in self.p.items():
            np.testing.assert_array_equal(original[k], full[k])
            np.testing.assert_array_equal(g[k], same[k])
            # 64 full and 48 prefix targets out of the original denominator 128.
            np.testing.assert_allclose(g[k], 0.5 * original[k] + 0.375 * prefix[k], atol=1e-12)
            idx = np.unravel_index(abs(g[k]).argmax(), w.shape)
            old = w[idx]
            w[idx] = old + 1e-5
            plus = loss_and_grad(self.p, x, y, weights=mask)[0]
            w[idx] = old - 1e-5
            minus = loss_and_grad(self.p, x, y, weights=mask)[0]
            w[idx] = old
            self.assertAlmostEqual(g[k][idx], (plus - minus) / 2e-5, places=7)
