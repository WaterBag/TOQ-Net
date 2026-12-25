"""Endpoint, censoring, point-label, and data-cleaning regression tests."""
from io import BytesIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_preparation.targets import endpoints, has_followup, increased, point_targets
from data_preparation.prepare import FEATURES, assemble, grade, renal, training_stats, write_packet
from data_preparation.urine import coverage, score_grid, urine_arrays
from models.sofa_trend import trend_inputs
from test_amsterdam import AmsterdamTests
from test_eicu import EicuRules
from test_mimic import MimicTests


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

    def test_eicu_infection_regex_and_sofa_filter(self):
        from data_preparation import eicu

        self.assertIsNone(eicu.INFECTION_RE.search("routine labs"))
        self.assertIsNone(eicu.INFECTION_RE.search("saline solution"))
        self.assertIsNone(eicu.INFECTION_RE.search("therapeutic hypothermia"))
        self.assertIsNone(eicu.INFECTION_RE.search("drug-eluting stent"))
        self.assertIsNotNone(eicu.INFECTION_RE.search("complicated UTI"))
        self.assertIsNotNone(eicu.INFECTION_RE.search("urinary tract infection"))

        cohort = pd.DataFrame({"patientunitstayid": [1, 2], "unitdischargeoffset": [50 * 60, 50 * 60]})
        feats = pd.DataFrame({"stay_id": [1, 1, 2, 2], "hour": [0, 60, 0, 1]})
        sofa = pd.DataFrame({"stay_id": [1, 1, 2, 2], "hour": [0, 60, 0, 1], "sofa_total": [1, 4, 2, 1]})
        c_out, f_out, s_out = eicu.filter_sofa_cohort(cohort, feats, sofa, min_sofa=2)
        self.assertEqual(c_out["patientunitstayid"].tolist(), [2])
        self.assertEqual(s_out["stay_id"].unique().tolist(), [2])

    def test_fixed_read_prediction_allows_short_stay_at_long_horizon(self):
        from evaluation.fixed import read_prediction

        # Horizon 16h -> 56 queries; stay 0 has valid queries, stay 1 has 0 valid queries
        m = np.zeros((2, 56), dtype=bool)
        m[0, :10] = True
        p = np.full((2, 56, 6), 0.1, dtype=np.float32)
        y = np.zeros((2, 56, 6), dtype=np.uint8)
        obs = np.ones((2, 56, 6), dtype=bool)
        fp = BytesIO()
        np.savez(fp, prob=p, target=y, mask=m, observed=obs, ids=np.array([1, 2]), horizon=16)
        fp.seek(0)
        d = read_prediction(fp)
        self.assertEqual(d["mask"].shape, (2, 56))


class HourlyScores(unittest.TestCase):
    def test_exact_lab_boundaries(self):
        for dtype in (np.float32, np.float64):
            for cuts in ([1.2, 2, 6, 12], [1.2, 2, 3.5, 5]):
                exact = np.asarray([cuts], dtype=dtype)
                np.testing.assert_array_equal(grade(exact, cuts), [[1, 2, 3, 4]])
                np.testing.assert_array_equal(grade(np.nextafter(exact, 0), cuts), [[0, 1, 2, 3]])
            platelets = np.array([[np.nan, 150, 149, 100, 99, 50, 49, 20, 19, np.nan]], dtype=dtype)
            np.testing.assert_array_equal(grade(platelets, [150, 100, 50, 20], True),
                                          [[0, 0, 1, 1, 2, 2, 3, 3, 4, 4]])

    def test_renal_updates_and_resets(self):
        creat = np.full((2, 72), np.nan, dtype=np.float32)
        urine = np.full_like(creat, np.nan)
        creat[0, [1, 26, 30]] = [1.2, 2., 5.]
        urine[0, [22, 23, 28, 29]] = [100, 199, 200, 500]
        urine[1, [23, 28, 33]] = [499, 0, 500]
        base, score = renal(creat, urine)
        self.assertEqual(score[0, [0, 1, 22, 23, 24, 25, 26, 28, 29, 30]].tolist(),
                         [0, 1, 1, 4, 4, 4, 2, 3, 2, 4])
        self.assertEqual(score[1, [22, 23, 25, 28, 29, 32, 33]].tolist(), [0, 3, 3, 4, 4, 4, 0])
        self.assertEqual(base[0, 24], 1)

    def test_coverage_bounds_net_and_hourly_max(self):
        rows = [(0, 23, 220), (1, 30, 300), (2, 23, 220), (3, 30.01, 300),
                (4, 1, -10), (4, 24, 110), (5, 1, -10), (5, 1, 40), (5, 24, 90),
                (6, 0, 100), (6, 23, 100), (6, 23.5, 130), (7, 22, 500),
                (8, 1, 200), (8, 7, 100), (8, 30, 190)]
        events = pd.DataFrame(rows, columns=["pos", "t", "vol"])
        windows = coverage(events, np.array([1., 0, 1.01, 0, 0, 0, 0, 0, 0]))
        grid = score_grid(windows, 9)
        self.assertAlmostEqual(grid[0, 23], 240.)
        self.assertAlmostEqual(grid[1, 30], 240.)
        self.assertTrue(np.isnan(grid[[2, 3, 4, 7]]).all())
        self.assertEqual(grid[5, 24], 120.)
        self.assertAlmostEqual(grid[6, 23], max(200 * 24 / 23, 230 * 24 / 23.5))
        self.assertEqual(grid[8, 30], 240.)

    def test_released_volume_and_no_retroactive_urine(self):
        events = pd.DataFrame([(0, 1., 24., 400.), (0, 23., 23., 100.), (0, 25., 25., -50.),
                               (0, 26., np.nan, 100.), (0, 30., 30., 500.)],
                              columns=["pos", "t", "available", "vol"])
        measured, available, trend = urine_arrays(events, np.array([30.]), np.array([0.]))
        self.assertAlmostEqual(measured[0, 23], 500 * 24 / 23)
        self.assertAlmostEqual(trend[0, 23], 100 * 24 / 23)
        self.assertTrue(np.isnan(trend[0, 24]))
        self.assertEqual(np.flatnonzero(np.isfinite(available[0])).tolist(), [23, 24])
        self.assertEqual(available[0, 24], 400.)


def synthetic_core():
    values = np.full((10, 72, 38), np.nan, dtype=np.float32)
    values[:, 0] = 1.
    values[:, :, [16, 18, 31]] = np.nan
    raw = values.copy()
    raw[:, 0, [16, 18, 31]] = [90., 2., 6.]
    values[:, 2, [16, 18, 31]] = [90., 2., 6.]
    values[:, 5, :] = 1000.
    urine = pd.DataFrame({"pos": [0], "t": [1.], "available": [2.], "vol": [100.]})
    core = dict(ids=np.arange(len(raw)), fu=np.full(len(raw), 5.5), first=np.zeros(len(raw)),
                raw=raw, x=values, urine=urine)
    for key in ("resp", "cv", "cns", "resp_available", "cv_available", "cns_available"):
        core[key] = np.zeros((len(raw), 72), dtype=np.int8)
    return core


class PacketTests(unittest.TestCase):
    def test_clocks_baseline_and_complete_hours(self):
        for dataset in ("mimic", "eicu", "amsterdam"):
            packet, x, baseline = assemble(dataset, synthetic_core())
            self.assertEqual(x[0, 0, 16], 90.)
            self.assertTrue(np.isnan(x[0, 2, 16]) and np.isnan(x[0, 0, 18]))
            self.assertEqual(x[0, 2, 18], 2.)
            self.assertTrue(np.isnan(x[:, 5:]).all())
            self.assertEqual(baseline.creatinine.iloc[0], 2.)
            self.assertEqual(packet["sofa"][0, 0].tolist(), [0, 2, 3, 0, 0, 2])
            if dataset == "mimic":
                self.assertEqual(packet["trend_sofa"][0, 0].tolist(), [0, 2, 0, 0, 0, 0])
                self.assertEqual(packet["trend_sofa"][0, 2].tolist(), [0, 2, 3, 0, 0, 2])
                self.assertFalse(np.shares_memory(packet["sofa"], packet["trend_sofa"]))
            else:
                self.assertNotIn("trend_sofa", packet)

    def test_statistics_exclude_partial_and_held_out_hours(self):
        core = synthetic_core()
        core["x"][:, 1, 0] = 3.
        core["x"][np.random.default_rng(11).permutation(10)[7:], 0, :] = 900.
        core["urine"] = pd.DataFrame(dict(pos=np.arange(10), t=1., available=2., vol=10.))
        packet, x, _ = assemble("mimic", core)
        mean, std = training_stats(x, packet["train"])
        self.assertEqual((mean[0], std[0]), (2., 1.))
        self.assertEqual((mean[16], std[16]), (90., 1.))
        self.assertEqual(mean.dtype, np.float64)

    def test_packet_round_trip_and_frozen_scaler(self):
        core = synthetic_core()
        core["urine"] = pd.DataFrame(dict(pos=np.arange(10), t=1., available=2., vol=10.))
        core["raw"][:, 0, 18] = 3.5
        core["x"][:, 2, 18] = np.nan
        core["x"][:, 3, 18] = 2.
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            work = Path(tmp)
            args = SimpleNamespace(dataset="mimic", work=work, output=work / "mimic.npz",
                                   stats=work / "mimic_stats.npz")
            write_packet(args, core)
            baseline = pd.read_csv(work / "first24.csv")
            self.assertEqual(baseline.shape, (10, 12))
            self.assertEqual(baseline.creatinine.iloc[0], 3.5)
            with np.load(args.output) as packet:
                self.assertEqual(list(packet["features"]), FEATURES)
                self.assertEqual(packet["sofa"][0, 0, 5], 3)
                self.assertEqual(packet["trend_sofa"][0, 0, 5], 0)
                self.assertEqual(packet["trend_sofa"][0, 3, 5], 2)
                self.assertFalse(packet["mask"][:, 5:].any())
                self.assertFalse(packet["value"][~packet["mask"]].any())
            core["x"][:, 0, 0] = 100.
            for dataset in ("eicu", "amsterdam"):
                args.dataset, args.output = dataset, work / (dataset + ".npz")
                write_packet(args, core)
                with np.load(args.output) as packet:
                    self.assertNotIn("trend_sofa", packet.files)
                    self.assertEqual(packet["value"][0, 0, 0], 5.)
                    self.assertEqual(packet["value"].dtype, np.float32)
            with np.load(args.stats) as stats:
                self.assertEqual(stats["mean"][0], 1.)
                self.assertEqual(stats["std"][0], 1.)

    def test_eicu_partial_hour_is_for_entry_only(self):
        core = synthetic_core()
        core["raw"][:] = np.nan
        core["cv"][0, 5] = 2
        core["cv"][1, 6] = 2
        packet, x, _ = assemble("eicu", core)
        self.assertEqual(packet["ids"].tolist(), [0])
        self.assertTrue(np.isnan(x[:, 5:]).all())
        _, valid = point_targets(packet["sofa"], packet["followup"], 4)
        self.assertEqual(valid.sum(), 1)

    def test_trend_features_never_use_label_sofa(self):
        packet, x, _ = assemble("mimic", synthetic_core())
        packet["mask"] = np.isfinite(x)
        inputs = trend_inputs(packet, 4)
        np.testing.assert_array_equal(inputs[..., 0], packet["trend_sofa"][:, :68])
        packet["sofa"][:] = 4
        np.testing.assert_array_equal(trend_inputs(packet, 4), inputs)
        packet["trend_sofa"][0, 0, 0] = 5
        with self.assertRaisesRegex(ValueError, "trend_sofa"):
            trend_inputs(packet, 4)
        del packet["trend_sofa"]
        with self.assertRaisesRegex(ValueError, "trend_sofa"):
            trend_inputs(packet, 4)


if __name__ == "__main__":
    unittest.main()
