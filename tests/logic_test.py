"""Endpoint, censoring, point-label, and data-cleaning regression tests."""
from pathlib import Path
import sys
import tempfile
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

    def test_amsterdam_bugfix_invariants(self):
        import pandas as pd
        from data_preparation import amsterdam as am

        self.assertEqual(am.FEATURE_MAP.get(6813), ["bilirubin_total"])
        self.assertNotIn(6812, am.FEATURE_MAP)
        self.assertEqual(am.FEATURE_MAP.get(9960), ["hemoglobin"])
        self.assertEqual(am.FEATURE_MAP.get(10286), ["hemoglobin"])
        self.assertEqual(am.FEATURE_MAP.get(11423), ["hematocrit"])
        self.assertEqual(am.FEATURE_MAP.get(11545), ["hematocrit"])
        self.assertEqual(am.FEATURE_MAP.get(16625), ["ph"])
        for apache_id in (13076, 14471, 16629):
            self.assertNotIn(apache_id, am.FEATURE_MAP)
            self.assertNotIn(apache_id, am.FIO2_SUPPORT_ITEMIDS)
        self.assertEqual(am.FEATURE_MAP.get(6789), ["inr"])
        self.assertEqual(am.RANGE_LIMITS.get("orig_urineoutput")[0], 0)
        # Intubated GCS verbal codes must never drop below 1
        self.assertEqual(am.GCS_COMPONENT_ITEMS[19637][1](9), 1)
        self.assertEqual(am.GCS_COMPONENT_ITEMS[19640][1](15), 1)
        # Interval alignment must subtract admittedat
        grid = pd.DataFrame({"admissionid": [1, 1, 1], "hour": [0, 1, 2]})
        admitted = {1: 100 * am.MS_PER_HOUR}
        intervals = pd.DataFrame({"admissionid": [1], "start": [101 * am.MS_PER_HOUR], "stop": [102 * am.MS_PER_HOUR]})
        am.add_interval_feature(grid, intervals, "orig_vent", admitted)
        self.assertTrue(pd.isna(grid.loc[0, "orig_vent"]))
        self.assertEqual(grid.loc[1, "orig_vent"], 1.0)
        self.assertTrue(pd.isna(grid.loc[2, "orig_vent"]))

    def test_mimic_temp_and_arterial_po2_fixes(self):
        import pandas as pd
        from data_preparation import mimic_hourly as mh

        self.assertNotIn(223835, mh.ITEMID_MAP["ph"])
        self.assertNotIn(50831, mh.ITEMID_MAP["ph"])
        self.assertEqual(mh.ITEMID_MAP["calcium"], [50893])
        # Fahrenheit temp (98.6 F -> 37.0 C) must survive conversion before (20, 45) filtering
        chunk = pd.DataFrame({
            "stay_id": [1, 1],
            "itemid": [223761, 223762],
            "charttime": ["2020-01-01 00:30:00", "2020-01-01 01:30:00"],
            "valuenum": [98.6, 37.5],
        })
        intime_map = pd.Series(pd.to_datetime(["2020-01-01 00:00:00"]), index=[1])
        mean_acc, min_acc, max_acc, sum_acc = {}, {}, {}, {}
        mh._process_chunk(
            chunk, "charttime", "valuenum", intime_map, {1},
            {223761: ["temp"], 223762: ["temp"]},
            mean_acc, min_acc, max_acc, sum_acc,
        )
        self.assertIn("temp", max_acc)
        self.assertAlmostEqual(float(max_acc["temp"].loc[(1, 0), "value"]), 37.0, places=4)
        self.assertAlmostEqual(float(max_acc["temp"].loc[(1, 1), "value"]), 37.5, places=4)

        # Lab PO2 (50821) and PaCO2 (50818) must keep only arterial specimen_ids
        lab_chunk = pd.DataFrame({
            "specimen_id": [10, 20, 10, 20, 30],
            "itemid": [50821, 50821, 50818, 50818, 50820],
            "valuenum": [95.0, 42.0, 40.0, 48.0, 7.38],
        })
        filtered = mh._filter_arterial_po2_labs(lab_chunk, {10})
        self.assertEqual(filtered["specimen_id"].tolist(), [10, 10, 30])
        self.assertEqual(mh.ITEMID_MAP["urine_output"], [226559, 226560, 226561, 226567])

    def test_amsterdam_fio2_deduplication_is_order_invariant(self):
        import pandas as pd
        from data_preparation import amsterdam as am

        tbl = pd.DataFrame({
            "admissionid": [1, 1, 1],
            "fio2_measuredat": [1000.0, 1000.0, 1000.0],
            "itemid": [12282, 12279, 8845],
            "fio2": [0.40, 0.55, 0.30],
            "ventilatory_support": [True, True, False],
        })
        a = am.deduplicate_fio2_table(tbl)
        b = am.deduplicate_fio2_table(tbl.iloc[::-1].reset_index(drop=True))
        self.assertEqual(len(a), 1)
        self.assertEqual(float(a["fio2"].iloc[0]), 0.55)
        self.assertEqual(float(b["fio2"].iloc[0]), 0.55)

    def test_eicu_infection_regex_and_sofa_filter(self):
        import pandas as pd
        try:
            from data_preparation import eicu
        except ImportError as exc:
            self.skipTest(f"Optional eICU dependency missing: {exc}")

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
        import numpy as np
        try:
            from evaluation.fixed import read_prediction
        except ImportError as exc:
            self.skipTest(f"Optional evaluation dependency missing: {exc}")

        # Horizon 16h -> 56 queries; stay 0 has valid queries, stay 1 has 0 valid queries
        m = np.zeros((2, 56), dtype=bool)
        m[0, :10] = True
        p = np.full((2, 56, 6), 0.1, dtype=np.float32)
        y = np.zeros((2, 56, 6), dtype=np.uint8)
        obs = np.ones((2, 56, 6), dtype=bool)
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "pred.npz"
            np.savez(fp, prob=p, target=y, mask=m, observed=obs, ids=np.array([101, 102]), horizon=16)
            d = read_prediction(fp)
            self.assertEqual(d["mask"].shape, (2, 56))


if __name__ == "__main__":
    unittest.main()
