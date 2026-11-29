"""Dependency-free endpoint, censoring and point-label tests on artificial examples."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_preparation.targets import endpoints, has_followup, increased


class PointTask(unittest.TestCase):
    def test_all_query_ranges(self):
        for horizon, count in ((4, 68), (8, 64), (16, 56), (24, 48)):
            pairs = endpoints(horizon)
            self.assertEqual(pairs, [(t, t + horizon) for t in range(count)])
            self.assertEqual(pairs[-1][1], 71)

    def test_intermediate_peak_is_not_an_endpoint_event(self):
        scores = [1, 4, 3, 0, 1]
        now, future = endpoints(4)[0]
        self.assertFalse(increased(scores[now], scores[future]))
        scores[future] = 2
        self.assertTrue(increased(scores[now], scores[future]))

    def test_query_requires_complete_target_hour(self):
        for horizon in (4, 8, 16, 24):
            _, target = endpoints(horizon)[0]
            self.assertFalse(has_followup(target, target + .999))
            self.assertTrue(has_followup(target, target + 1))
            self.assertFalse(has_followup(71, 71.99))
            self.assertTrue(has_followup(71, 72))

    def test_invalid_horizon(self):
        with self.assertRaises(ValueError):
            endpoints(0)


if __name__ == "__main__":
    unittest.main()
