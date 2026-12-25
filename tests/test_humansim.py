from pathlib import Path
import unittest

import numpy as np

from humansim import adaptive_shift, aggregate, align, calibrate, fit, profile_weights, rate_weights
from humansim.audit import bounds, summarize_replicates, verify
from humansim.demo import survey


class SurveyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.st, cls.history, cls.cal, cls.test = survey()
        cls.mass = cls.test[..., 0]
        cls.raw = fit(cls.history, cls.x, cls.st, [1, 2, 3], 4)
        cls.baseline = fit(cls.history, cls.x, cls.st, [1, 2, 3], 4, target=cls.mass)

    def test_shared_calibration(self):
        for q in (self.raw, self.baseline):
            p = calibrate(q, self.cal, self.st)
            self.assertTrue(np.all((p > 0) & (p < 1)))
            self.assertEqual(p.shape, self.test[..., 2:].shape)
            alt = self.cal.copy()
            alt[:2, :, 2:] = 0
            changed = calibrate(q, alt, self.st)
            np.testing.assert_array_equal(p[2:], changed[2:])
            self.assertFalse(np.allclose(p[:2], changed[:2]))

    def test_county_targets_including_endpoints(self):
        t = np.linspace(0, 1, 16).reshape(8, 2)
        p = align(self.raw, self.mass, t)
        self.assertTrue(np.all((p >= 0) & (p <= 1)))
        np.testing.assert_allclose(aggregate(self.mass, p), t, atol=1e-12)
        self.assertTrue(np.all(np.diff(np.take_along_axis(p, self.raw.argsort(1), 1), axis=1) >= -1e-12))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit(self.history, self.x, self.st, [1, 2, 4], 4)
        with self.assertRaises(ValueError):
            fit(self.history, self.x, self.st, [1, 2, 3], 4, target=-self.mass)
        with self.assertRaises(ValueError):
            calibrate(self.raw, np.zeros_like(self.cal), self.st)
        with self.assertRaises(ValueError):
            adaptive_shift(np.ones((2, 1, 1, 8)), self.st)

    def test_weighted_mean(self):
        w = np.array([[1., 4.]])
        np.testing.assert_allclose(aggregate(w, np.array([[[0.], [1.]]])), [[0.8]])

    def test_simplex(self):
        truth = np.linspace(0.2, 0.6, 8)
        error = np.tile([0.01, 0.25], (8, 1))
        gram = np.diag([0.1, 0.2])
        profile = profile_weights(gram, error, self.st)
        rate = rate_weights(truth[:, None] + error, truth, self.st)
        # For two profiles, minimizing the quadratic on (t, 1-t) has a closed form.
        v = gram + np.outer(error[0], error[0]) + 1e-5 * np.eye(2)
        optimum = (v[1, 1] - v[0, 1]) / (v[0, 0] + v[1, 1] - 2 * v[0, 1])
        self.assertAlmostEqual(profile[0], optimum, places=6)
        self.assertAlmostEqual(rate[0], 1, places=6)
        for w in (profile, rate):
            self.assertTrue(np.all(w >= 0))
            self.assertAlmostEqual(w.sum(), 1)

    def test_three_periods(self):
        x = np.broadcast_to(np.arange(8) / 100, (3, 2, 1, 8)).copy()
        np.testing.assert_allclose(adaptive_shift(x, self.st), x[0] - x.mean(), atol=1e-12)
        np.testing.assert_allclose(adaptive_shift(np.ones_like(x), self.st), 0, atol=1e-12)
        x[1] *= -1
        np.testing.assert_allclose(adaptive_shift(x, self.st), 0, atol=1e-12)

    def test_gain_leaves_target_out(self):
        x = np.random.default_rng(39).normal(size=(3, 4, 2, 8))
        _, a, b = adaptive_shift(x, self.st, return_gains=True)
        x[..., :2] *= 12
        _, c, d = adaptive_shift(x, self.st, return_gains=True)
        np.testing.assert_allclose(a[..., :2], c[..., :2], atol=1e-12)
        np.testing.assert_allclose(b[..., :2], d[..., :2], atol=1e-12)


class EvidenceTests(unittest.TestCase):
    def test_pairing_and_ties(self):
        data = np.zeros((80, 43, 1))
        data[:, 0] = 1
        data[:, 1] = -1
        sums = summarize_replicates(data)[:, 0]
        np.testing.assert_allclose(sums, [0, 160])
        hi, _, wins, p, _ = bounds(np.zeros(43), sums, 6, 12, 1)
        self.assertGreater(hi, 0)
        self.assertEqual((wins, p), (0, 1))

    def test_replay(self):
        n, rows, counts = verify(Path(__file__).resolve().parents[1] / "results")
        self.assertEqual((n, len(rows)), (1309, 320))
        self.assertEqual(sum(r[-1] for r in rows if r[0] == 19 and r[3] == "RakingLogit"), 2)
        self.assertEqual(sum(r[-1] for r in rows if r[0] == 23 and r[3] == "PLACES_MRP_rate"
                             and r[2] == "county_age_secondary"), 2)
        self.assertFalse(any(r[-1] for r in rows if r[0] == 30))
        np.testing.assert_array_equal(counts["RakingLogit"], [24, 24, 21, 24, 0])


if __name__ == "__main__":
    unittest.main()
