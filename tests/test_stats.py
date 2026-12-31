import unittest

from rollout_gate.stats import bootstrap_interval, cluster_means, mean


class ClusterTests(unittest.TestCase):
    def test_repeats_are_averaged_within_prompt_first(self):
        # Prompt A has 3 repeats, prompt B has 1. Clusters count once each.
        means = cluster_means({"A": [1.0, 1.0, 1.0], "B": [-1.0]})
        self.assertEqual(means, [1.0, -1.0])
        self.assertEqual(mean(means), 0.0)

    def test_order_is_deterministic(self):
        self.assertEqual(cluster_means({"b": [2.0], "a": [1.0]}), [1.0, 2.0])


class BootstrapTests(unittest.TestCase):
    def test_same_seed_same_interval(self):
        values = [0.0, 1.0, 2.0, -1.0, 0.5, 1.5, 0.2, 0.8]
        self.assertEqual(
            bootstrap_interval(values, resamples=500, seed=3),
            bootstrap_interval(values, resamples=500, seed=3),
        )

    def test_interval_contains_mean_and_is_ordered(self):
        values = [0.0, 1.0, 2.0, -1.0, 0.5, 1.5, 0.2, 0.8, 0.9, 1.1]
        lo, hi = bootstrap_interval(values, resamples=1000)
        self.assertLessEqual(lo, mean(values))
        self.assertGreaterEqual(hi, mean(values))
        self.assertLess(lo, hi)

    def test_constant_values_give_degenerate_interval(self):
        self.assertEqual(bootstrap_interval([0.0, 0.0, 0.0]), (0.0, 0.0))

    def test_bad_arguments_rejected(self):
        with self.assertRaises(ValueError):
            bootstrap_interval([])
        with self.assertRaises(ValueError):
            bootstrap_interval([1.0], confidence=1.5)
        with self.assertRaises(ValueError):
            bootstrap_interval([1.0], resamples=10)


if __name__ == "__main__":
    unittest.main()
