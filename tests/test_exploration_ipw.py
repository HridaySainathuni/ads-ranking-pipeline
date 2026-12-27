import unittest

import numpy as np
import pandas as pd

from adrank import ope, world
from adrank.features import FEATURE_COLUMNS
from adrank.models import train_gbdt


class ExplorationTests(unittest.TestCase):
    def test_hand_computed_marginals(self):
        probs = world.slate_propensities(np.array([[1, 3, 2, 0]]), 0.2, 3)
        np.testing.assert_allclose(probs[0], [[.05, .85, .05, .05],
                                            [.05, .05, .85, .05],
                                            [.85, .05, .05, .05]])
        np.testing.assert_allclose(probs.sum(axis=2), 1)
        np.testing.assert_allclose(world.slate_propensities(np.ones((1, 4)), 1), .25)

    def test_logged_propensity_matches_policy_and_unique_ads(self):
        w = world.make_world(n_users=50, n_ads=30, seed=1)
        batch = world.log_exploration(w, 2, 300, 2, epsilon=.4)
        self.assertTrue(all(len(set(row)) == len(row) for row in batch.candidates))
        selected = np.take_along_axis(batch.candidates, batch.selected, axis=1)
        np.testing.assert_array_equal(selected.ravel(), batch.impressions["ad_id"])
        np.testing.assert_array_equal(batch.impressions["slot"], np.tile(range(3), 600))
        expected = batch.propensities[np.arange(600)[:, None], np.arange(3), batch.selected]
        np.testing.assert_allclose(expected.ravel(), batch.impressions["propensity"])
        np.testing.assert_array_equal(world.log_impressions(w, 2, 300, 2, epsilon=.4)["click"],
                                      batch.impressions["click"])
        self.assertNotIn("propensity", world.log_impressions(w, 2, 300, 2))

    def test_uniform_exploration_empirical_frequency(self):
        w = world.make_world(n_users=20, n_ads=4, seed=2)
        batch = world.log_exploration(w, 1, 6000, 9, epsilon=.4)
        scores = w.ad_bid[batch.candidates]
        greedy = np.argsort(-scores, axis=1, kind="stable")[:, :3]
        # Per-slot match has probability (1-eps) + eps/4 = .7.
        np.testing.assert_allclose((greedy == batch.selected).mean(axis=0), .7, atol=.025)
        np.testing.assert_allclose(batch.propensities.sum(axis=2), 1)

    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            world.slate_propensities(np.ones((1, 4)), 1.1)
        with self.assertRaises(ValueError):
            world.slate_propensities(np.ones((1, 2)), .1)


class EstimatorTests(unittest.TestCase):
    def test_known_value(self):
        # 25% choose action A (reward 1), 75% B (reward 0); target always A.
        y = np.array([1, 0, 0, 0])
        logging = np.array([.25, .75, .75, .75])
        target = np.array([1, 0, 0, 0])
        result = ope.evaluate(y, logging, target, np.zeros(4), np.zeros(4), clip=2)
        self.assertEqual(result["naive"].value, .25)
        self.assertEqual(result["ips"].value, 1)
        self.assertEqual(result["snips"].value, 1)
        self.assertEqual(result["dr"].value, 1)
        self.assertEqual(result["clipped_ips"].value, .5)
        self.assertEqual(result["ips"].effective_sample_size, 1)

    def test_dr_exact_model(self):
        result = ope.evaluate(np.array([.3, .1]), np.array([.2, .8]), np.array([1, 0]),
                              np.array([.3, .1]), np.full(2, .3))
        self.assertAlmostEqual(result["dr"].value, .3)

    def test_zero_propensity_exclusion(self):
        result = ope.evaluate(np.array([1, 999]), np.array([.5, 0]), np.array([.5, 1]),
                              np.zeros(2), np.zeros(2))
        self.assertEqual(result["ips"].value, 1)
        np.testing.assert_equal(ope.importance_weights(np.array([0., .5]), np.ones(2)), [0., 2.])

    def test_no_target_matches(self):
        result = ope.evaluate(np.ones(2), np.ones(2), np.zeros(2), np.zeros(2), np.full(2, .2))
        self.assertIsNone(result["snips"].value)
        self.assertEqual(result["ips"].effective_sample_size, 0)
        self.assertEqual(result["dr"].value, .2)

    def test_validation(self):
        for logging in (np.array([-1.]), np.array([np.nan]), np.array([2.])):
            with self.assertRaises(ValueError):
                ope.importance_weights(logging, np.ones(1))
        with self.assertRaises(ValueError):
            ope.evaluate(np.ones(1), np.zeros(1), np.ones(1), np.ones(1), np.ones(1))

    def test_weighted_calibration(self):
        rng = np.random.default_rng(2)
        rows = pd.DataFrame(rng.random((1000, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
        rows["click"] = rng.integers(0, 2, len(rows))
        weights = np.where(rows.click, 3., 1.)
        model = train_gbdt(rows, rows, n_trees=5, sample_weight=weights, calibration_weight=weights)
        self.assertAlmostEqual(np.average(model.predict(rows), weights=weights),
                               np.average(rows.click, weights=weights), places=7)


if __name__ == "__main__":
    unittest.main()
