"""Synthetic tests for eICU measurement clocks and minute-level evidence."""

import unittest

import numpy as np
import pandas as pd

from data_preparation import eicu
from data_preparation.eicu_events import Timeline, dose_evidence, invasive_at, score_gcs
from data_preparation.eicu_oxygen import pair_resp


def timeline(rows):
    return pd.DataFrame(rows, columns=["idx", "t", "available", "state", "rank"])


def gases(rows):
    return pd.DataFrame(rows, columns=["pos", "t", "available", "num"])


class EicuRules(unittest.TestCase):
    def test_drug_limits_conflicts_stops_and_prefixes(self):
        stream = pd.DataFrame([
            (0, 0, 1), (0, 90, 0), (0, 120, 1), (0, 600, 0), (0, 661, 1),
            (1, 59, 1), (1, 61, 0), (1, 120, 1), (1, 120, 0), (1, 180, 2),
            (2, 5, 1), (2, 120, 2), (2, 240, 1), (2, 360, 0),
            (3, 0, 1), (3, 60, 0), (3, 180, 1), (3, 420, 1), (3, 599, 0),
            (4, 60, 1), (5, 0, 1),
        ], columns=["idx", "t", "state"])
        cutoff = np.array([4320] * 4 + [60, 4320])
        raw, x = dose_evidence(6, stream, cutoff)
        np.testing.assert_array_equal(raw[0, :14], [1] * 8 + [np.nan, np.nan, 0, 1, 1, np.nan])
        np.testing.assert_array_equal(x[0, :5], [1, 0, 1, np.nan, np.nan])
        np.testing.assert_array_equal(raw[1, :4], [1, 1, np.nan, np.nan])
        np.testing.assert_array_equal(x[1, :4], [1, 1, np.nan, np.nan])
        np.testing.assert_array_equal(raw[2, :7], [1, 1, np.nan, np.nan, 1, 1, 0])
        np.testing.assert_array_equal(raw[3, :4], [1, 0, np.nan, 1])
        self.assertTrue(np.isnan(raw[4]).all())
        self.assertEqual(raw[5, 0], 1)
        self.assertTrue(np.isnan(raw[5, 1:]).all())
        for t in [60, 120, 180, 240, 360, 420, 600, 720]:
            truncated = dose_evidence(6, stream, np.minimum(cutoff, t))[1]
            np.testing.assert_array_equal(x[:, :t // 60], truncated[:, :t // 60])

    def test_norepinephrine_stops_and_conflicting_pump(self):
        rows = pd.DataFrame([(0, 0, "norepinephrine", 1, 1), (0, 60, "levophed", 0, 1)],
                            columns=["idx", "t", "drug", "drugrate", "infusionrate"])
        drug, x = eicu.drugs(rows, np.array([4320]))
        np.testing.assert_array_equal(x[0, :3, 3], [1, np.nan, np.nan])
        np.testing.assert_array_equal(eicu.cv_score(drug, np.full((1, 72), 80))[0], [3] + [0] * 71)
        drug = np.full((1, 6, 4), np.nan)
        drug[0, 2:, :] = np.eye(4)
        np.testing.assert_array_equal(eicu.cv_score(drug, np.array([[70, 69, 65, 80, 70, 55]])),
                                      [[0, 1, 2, 2, 3, 3]])

    def test_lab_offsets_and_discharge(self):
        labs = pd.DataFrame([(0, 5, 64, "creatinine", 1.5), (0, 7, np.nan, "creatinine", 1.0),
                             (0, 8, 90, "platelets x 1000", 85.), (0, 9, 4, "platelets x 1000", 91.),
                             (0, 120, 120, "creatinine", 3.), (0, 119, 120, "BUN", 20.)],
                            columns=["pos", "t", "recorded", "labname", "num"])
        raw = np.full((1, 72, 38), np.nan)
        x = raw.copy()
        eicu.lab_events(labs, np.array([120]), raw, x)
        np.testing.assert_array_equal(raw[0, :3, 18], [1.5, np.nan, np.nan])
        np.testing.assert_array_equal(x[0, :3, 18], [1., 1.5, np.nan])
        np.testing.assert_array_equal(raw[0, :2, 16], [85., np.nan])
        np.testing.assert_array_equal(x[0, :2, 16], [91., 85.])
        self.assertEqual(raw[0, 1, 17], 20.)
        self.assertTrue(np.isnan(x[0, :, 17]).all())

    def test_oxygenation_priority_proxy_and_support(self):
        air = Timeline(timeline([(0, 0, 0, 1, 2), (0, 43, 43, 0, 3), (0, 60, 60, 1, 3),
                                 (0, 120, 120, 0, 4), (0, 140, 250, 1, 3),
                                 (1, 0, 0, 2, 3), (2, 0, 0, 1, 1)]))
        vent = Timeline(timeline([(0, 5, 5, 1, 2), (0, 44, 44, 0, 1), (0, 61, 61, 1, 2),
                                  (1, 0, 0, 0, 1), (2, 0, 0, 1, 1)]))
        t = np.array([0, 5, 42, 43, 60, 61, 120, 141])
        np.testing.assert_array_equal(invasive_at(air, vent, np.zeros_like(t), t), [0, 1, 1, 0, 0, 1, 0, 1])
        self.assertFalse(invasive_at(air, vent, [0], [141], 180)[0])
        np.testing.assert_array_equal(invasive_at(air, vent, [1, 2, 2], [10, 359, 360]), [0, 1, 0])
        fio = gases([(0, 0, 0, 50), (1, 0, 0, 50), (2, 0, 0, 50)])
        po = gases([(0, 6, 6, 80), (0, 51, 51, 40), (0, 121, 121, 80), (1, 240, 240, 45), (2, 241, 241, 35)])
        sat = gases([(0, 40, 40, 51), (1, 12, 12, 49), (2, 13, 13, 50)])
        grades, pf, x = pair_resp(fio, po, sat, np.full(3, 4320), air, vent)
        self.assertEqual(pf[0, 0], 80)
        np.testing.assert_array_equal(grades[0, :3], [3, 3, 2])
        self.assertEqual(grades[1, 4], 2)
        self.assertTrue(np.isnan(pf[0, 1]) and np.isnan(pf[1, 0]) and np.isnan(pf[2, 4]))
        self.assertAlmostEqual(pf[2, 0], (50 / .5 - 64) / .84)
        np.testing.assert_array_equal(x, pf)

    def test_oxygenation_emits_only_at_release(self):
        air = Timeline(timeline([]))
        fio = gases([(0, 0, 0, 40), (0, 10, 126, 50), (0, 21, 21, 80)])
        po = gases([(0, 20, 65, 60)])
        sat = gases([(0, 11, 11, 90)])
        _, pf, x = pair_resp(fio, po, sat, np.array([4320]), air, air)
        self.assertEqual(pf[0, 0], 120)
        np.testing.assert_allclose(x[0, :4], [(90 / .4 - 64) / .84, 150, 120, np.nan])
        _, _, early = pair_resp(fio, po, sat, np.array([120]), air, air)
        np.testing.assert_array_equal(early[0, :2], x[0, :2])

    def test_intubation_gcs_needs_adjacent_exam_and_continuous_tube(self):
        airway = timeline([(0, 0, 0, 1, 2), (0, 43, 43, 0, 3), (0, 60, 60, 1, 3),
                           (0, 120, 120, 0, 4), (0, 140, 250, 1, 3)])
        anchor = pd.DataFrame([(0, 2, 2, 8), (0, 41, 41, 8), (0, 45, 45, 8),
                               (0, 63, 63, 8), (0, 140, 140, 8)], columns=["idx", "t", "available", "num"])
        parts = pd.DataFrame([(0, 2, 2, 3, "eyes", 2), (0, 2, 2, 4, "motor", 2),
                              (0, 2, 2, 1, "verbal", 2), (0, 140, 140, 1, "verbal", 2)],
                             columns=["idx", "t", "available", "num", "sublabel", "rank"])
        cutoff = np.array([4320])
        actual = score_gcs(anchor, parts, airway, cutoff, False)
        visible = score_gcs(anchor, parts, airway, cutoff, True)
        np.testing.assert_array_equal(actual[0, :3], [8, np.nan, 12])
        self.assertEqual(visible[0, 2], 8)
        a = pd.DataFrame([(0, 70, 70, 8)], columns=anchor.columns)
        p = parts.iloc[:2].copy()
        continuous = timeline([(0, 0, 0, 1, 2)])
        self.assertEqual(score_gcs(a, p, continuous, cutoff, False)[0, 1], 12)
        self.assertTrue(np.isnan(score_gcs(a, p, airway, cutoff, False)[0, 1]))
        p.loc[2] = [0, 37, 37, np.nan, "exam", 1]
        self.assertTrue(np.isnan(score_gcs(a, p, continuous, cutoff, False)[0, 1]))

    def test_synthetic_source_tables(self):
        import duckdb
        from data_preparation.prepare import assemble

        tables = {
            "vitalPeriodic": (
                "observationoffset heartrate systemicsystolic systemicdiastolic systemicmean respiration sao2 temperature",
                [(46, 80, 150, 91, 95, 9, 85, 36.), (331, 90, 127, 75, 82, 8, 93, 36.),
                 (332, 110, 60, 40, 45, 30, 55, 38.)]),
            "vitalAperiodic": (
                "observationoffset noninvasivesystolic noninvasivediastolic noninvasivemean", [(33, 138, 76, 85)]),
            "infusionDrug": ("infusionoffset drugname drugrate infusionrate", [(0, "Levophed", 1, 1)]),
            "respiratoryCare": ("respcarestatusoffset airwaytype ventstartoffset ventendoffset", [(5, "Oral ETT", 1, 0)]),
            "respiratoryCharting": ("respchartoffset respchartentryoffset respchartvaluelabel respchartvalue",
                                    [(10, 15, "FiO2", "0.5"), (15, 15, "PEEP", "5")]),
            "physicalExam": ("physicalexamoffset physicalexampath", [(8, "exam/airway/intubated")]),
            "treatment": ("treatmentoffset treatmentstring", [(62, "endotracheal tube removal")]),
            "lab": ("labresultoffset labresultrevisedoffset labname labresult",
                    [(20, 26, "paO2", 45), (50, 128, "platelets x 1000", 85), (332, 332, "creatinine", 3)]),
            "nurseCharting": ("nursingchartoffset nursingchartentryoffset nursingchartcelltypevallabel "
                              "nursingchartcelltypevalname nursingchartvalue",
                              [(18, 20, "Glasgow", "verbal", "1"), (18, 21, "Glasgow", "GCS Total", "8"),
                               (18, 61, "temperature", "temperature (F)", "98.6")]),
            "intakeOutput": ("intakeoutputoffset intakeoutputentryoffset celllabel cellpath cellvaluenumeric",
                             [(30, 61, "Foley", "output (ml)|Foley", 100)] * 2
                             + [(30, 61, "Foley", "output (ml)|Foley|irrigation", 50)]),
        }
        cohort = pd.DataFrame({"patientunitstayid": [1], "idx": [0], "unitdischargeoffset": [332]})
        with duckdb.connect() as con:
            for name, (cols, rows) in tables.items():
                con.register(name, pd.DataFrame(rows, columns=cols.split()).assign(patientunitstayid=1))
            core = eicu.hourly(con, cohort)
        packet, x, baseline = assemble("eicu", core)
        self.assertEqual(x.shape, (1, 72, 38))
        np.testing.assert_array_equal(x[0, 0, [3, 6, 7, 11, 16, 35, 37]], [85, 36, 12, 90, 85, 1, 1])
        np.testing.assert_array_equal(x[0, :2, 36], [np.nan, 100])
        self.assertTrue(np.isnan(x[0, 2, 16]))
        self.assertEqual(baseline.platelet.iloc[0], 85)
        self.assertEqual(packet["sofa"][0, 0, 1], 2)
        np.testing.assert_array_equal(core["raw"][0, [0, 5], 6], [37, 36])
        self.assertEqual(core["raw"][0, 5, 0], 90)
        self.assertTrue(np.isnan(core["raw"][0, 5, 18]))
        self.assertTrue(np.isnan(x[0, 5:]).all())
        self.assertEqual(core["resp"][0, 0], 4)
        np.testing.assert_array_equal(core["cv"][0, :2], [3, 0])
        np.testing.assert_array_equal(core["urine"].vol, [100])
