"""Synthetic AmsterdamUMCdb clock, support, and assessment checks."""
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd

from data_preparation import amsterdam as am
from data_preparation.prepare import assemble


H = am.MS_PER_HOUR


class AmsterdamTests(unittest.TestCase):
    def test_mapping_invariants(self):
        for item, name in [(6813, "bilirubin_total"), (9960, "hemoglobin"), (10286, "hemoglobin"),
                           (11423, "hematocrit"), (11545, "hematocrit"), (16625, "ph"), (6789, "inr")]:
            self.assertEqual(am.FEATURE_MAP[item], [name])
        for item in (6812, 13076, 14471, 16629):
            self.assertNotIn(item, am.FEATURE_MAP)
            self.assertNotIn(item, am.FIO2_SUPPORT_ITEMIDS)
        self.assertEqual(am.RANGE_LIMITS["orig_urineoutput"][0], 0)
        self.assertEqual(am.GCS_COMPONENT_ITEMS[19637][1](9), 1)
        self.assertEqual(am.GCS_COMPONENT_ITEMS[19640][1](15), 1)

    def test_prior_only_fio2_and_release_priority(self):
        with duckdb.connect() as con:
            con.execute(f"""
                CREATE TABLE pa AS SELECT 1 gas, 0 pos, {H}::BIGINT tm, {H}::BIGINT av, 80.0 po2;
                CREATE TABLE fi(pos INTEGER, tm BIGINT, av BIGINT, itemid INTEGER,
                                fio2 DOUBLE, priority INTEGER);
                INSERT INTO fi VALUES (0, -1, 0, 6699, 1, 2),
                                      (0, {H + H // 4}, {H + H // 4}, 12279, 0.8, 0)
            """)
            for online in (True, False):
                self.assertTrue(am.pairs(con, online).empty)
            con.execute(f"""INSERT INTO fi VALUES (0, 0, 0, 6699, .4, 2),
                              (0, {H - 1}, {3 * H}, 12279, .5, 0)""")
            self.assertEqual(am.pairs(con, False).ft.tolist(), [H - 1])
            self.assertEqual(am.pairs(con, True).ft.tolist(), [0])
            self.assertEqual(am.pairs(con, True, 2).ft.tolist(), [0])
            self.assertTrue(am.pairs(con, True, 1).empty)

    def test_support_is_assessed_at_each_sample(self):
        raw = np.full((1, 72, 38), np.nan)
        x = np.full_like(raw, np.nan)
        process = pd.DataFrame(dict(pos=[0, 0], itemid=[9328, 10740], a=[0, H//2], b=[H//2, H]))
        with duckdb.connect() as con:
            con.execute(f"""
                CREATE TABLE pa AS SELECT * FROM (VALUES
                    (1, 0, 0, 0, 150.), (2, 0, {H//2}, {H//2}, 75.)
                ) gas_rows(gas, pos, tm, av, po2);
                CREATE TABLE fi AS SELECT 0 pos, 0 tm, 0 av, 12279 itemid, 1. fio2, 0 priority
            """)
            with patch.object(am, "oxygen_sources"):
                resp = am.respiratory(con, process, raw, x)
        # The lower ratio was measured after invasive support ended.
        self.assertEqual(raw[0, 0, 11], 75)
        self.assertTrue(np.isnan(raw[0, 0, 37]))
        self.assertEqual(resp[0, :2].tolist(), [3, 3])

    def test_interval_endpoints_and_drug_exclusions(self):
        intervals = pd.DataFrame(dict(pos=[0, 0, 1, 1], a=[-1000, 2*H, H, H+1], b=[H, 3*H, H+1, 2*H]))
        exposed = am.interval_endpoint(intervals, 2)
        self.assertEqual(np.flatnonzero(exposed[0]).tolist(), [0, 2])
        self.assertEqual(np.flatnonzero(exposed[1]).tolist(), [1])
        active, segment = am.airway_at(intervals, [0]*4, [H-1, H, 2*H, 3*H])
        self.assertEqual(active.tolist(), [True, False, True, False])
        self.assertEqual(len(np.unique(segment)), 4)
        drugs = pd.DataFrame(dict(a=[0]*5, b=[H, H, H, H, 0], cat=[65, 65, 65, 24, 65],
                                  rate=[.1, .10001, 12, 2, 2], action=["a", "a", "Flush", "a", "a"]))
        self.assertEqual(am.drug_rule(drugs).index.tolist(), [1])

    def test_gcs_release_tube_and_previous_assessment_only(self):
        parts = pd.DataFrame([
            (0, 0, 0, "eye", 3, False, False, 0), (0, 0, 0, "motor", 5, False, False, 0),
            (0, 0, H, "verbal", 4, False, False, 0), (0, 6*H-1, 6*H-1, "eye", 4, False, False, 0),
            (0, 6*H, 6*H, "eye", 4, False, False, 0), (1, 0, 0, "motor", 6, False, False, 0),
            (1, H, H, "eye", 4, False, True, 1), (1, 2*H, 2*H, "motor", 5, False, True, 1),
            (1, 3*H, 3*H, "verbal", 3, False, False, 2),
            (2, 0, 0, "eye", 4, False, False, 0), (2, H, H, "motor", 6, False, False, 0),
            (2, 2*H, 2*H, "verbal", 5, False, False, 0)
        ], columns=["pos", "tm", "av", "comp", "score", "tube_chart", "airway", "episode"])
        with duckdb.connect() as con:
            for clock, start in (("tm", 0), ("av", 1)):
                valid = am.assessments(con, parts, clock).dropna(subset=["gcs"])
                self.assertEqual({(r.pos, r.hour): r.gcs for r in valid.itertuples()},
                                 {(0, start): 12, (0, 5): 13, (1, 2): 14})

    def test_synthetic_source_clocks_and_interventions(self):
        # Give the event tables a nonzero absolute origin and keep all data in memory.
        origin = 100 * H
        files = {
            "admissions": "admissionid,patientid,location,agegroup,lengthofstay,admittedat,dischargedat\n"
                          f"1,1,IC,40-49,48,{origin},{origin + 48*H - 1}\n",
            "sepsis3": "admissionid,sepsis_episode\n1,True\n",
            "listitems": "admissionid,itemid,measuredat,registeredat,valueid\n"
                         f"1,6732,{origin},{origin},2\n1,6734,{origin},{origin},2\n",
            "freetextitems": "admissionid,itemid,measuredat,registeredat,value\n"
                             f"1,11646,{origin},{origin + H},arterial\n"
        }
        read = pd.read_csv
        args = SimpleNamespace(db_root=Path("."), work=Path("."), chunk_size=2, sepsis3=Path("sepsis3.csv"))
        with duckdb.connect() as con:
            num = pd.DataFrame([
                (6642, 80, 0, 0, 0, 0), (6836, 176.8, 0, 0, H, 4*H), (6813, 34.208, 0, 0, None, 2*H),
                (6797, 98, 0, 0, 3*H, 4*H), (6797, 145, 0, H, None, None),
                (8794, 33, 6, 0, H, H), (8794, 66, 1, 0, 0, 0),
                (8794, -5, 6, 0, 0, 0), (7433, 80, 0, 0, 0, 0), (12279, 50, 0, 0, 0, 0),
                (12282, 60, 0, 0, 0, 0), (8845, 1, 0, 0, 0, 0), (6640, 75, 0, 47*H, 47*H, 47*H)
            ], columns=["itemid", "value", "unitid", "measuredat", "registeredat", "updatedat"])
            num["admissionid"] = 1
            for field in ("measuredat", "registeredat", "updatedat"):
                num[field] += origin
            con.register("numericitems", num)
            con.register("processitems", pd.DataFrame(dict(admissionid=[1], itemid=[9328],
                                                            start=[origin], stop=[origin + H])))
            con.register("drugitems", pd.DataFrame(dict(admissionid=[1], itemid=[7229], rate=[2.],
                                                        ordercategoryid=[65], action=["start"], rateunit=["ml/uur"],
                                                        start=[origin], stop=[origin + H])))
            with patch.object(am, "input_table", lambda path: path.stem), \
                 patch.object(duckdb, "connect", return_value=con), \
                 patch.object(pd, "read_csv", lambda path, **kw: read(StringIO(files[path.stem]), **kw)):
                core = am.extract(args)
        raw, x = core["raw"][0], core["x"][0]
        self.assertEqual(raw[0, [18, 31, 16]].tolist(), [2, 2, 98])
        self.assertTrue(np.isnan(x[0, [18, 31, 16]]).all())
        self.assertEqual(x[[1, 2, 3], [18, 31, 16]].tolist(), [2, 2, 98])
        self.assertTrue(np.isnan(x[47, 0]))
        self.assertEqual(core["urine"].to_numpy().tolist(), [[0, 0, 1, 33]])
        self.assertEqual(core["cv"][0, :3].tolist(), [3, 0, 0])
        self.assertEqual(raw[0, 7], 13)
        self.assertEqual(raw[0, 11], 160)
        self.assertEqual(x[1, 11], 160)
        self.assertEqual(core["resp"][0, :3].tolist(), [3, 3, 3])
        self.assertEqual(x[0, [35, 37]].tolist(), [1, 1])
        self.assertTrue(np.isnan(x[1, [35, 37]]).all())
        packet, values, baseline = assemble("amsterdam", core)
        self.assertEqual(values[0, 0, 16], 98)
        self.assertEqual(values[0, 1, 16], 145)
        self.assertTrue(np.isnan(values[0, 3, 16]))
        self.assertEqual(values[0, 1, 36], 33)
        self.assertEqual(baseline.loc[0, "creatinine"], 2)
        self.assertEqual(packet["sofa"][0, 0].tolist(), [3, 2, 2, 3, 1, 2])
