"""Synthetic MIMIC-IV source, timing and assessment checks."""
import unittest

import numpy as np

from data_preparation import mimic_hourly, mimic_sofa, prepare


class MimicTests(unittest.TestCase):
    def test_mimic_clocks_and_assessments(self):
        import duckdb

        with duckdb.connect() as c:
            c.execute("""
                CREATE TABLE cohort_source(stay_id) AS VALUES ('1');
                CREATE TABLE icustays_source(stay_id, subject_id, hadm_id, intime, outtime) AS
                    VALUES ('1', '2', '3', '2000-01-01 00:00:00', '2000-01-03 00:00:00');
                CREATE TABLE admissions_source(hadm_id, deathtime) AS VALUES ('3','2000-01-01 05:30:00');
                CREATE TABLE icustay_times_source(stay_id, intime_hr) AS VALUES ('1','2000-01-01 00:15:00');
                CREATE TABLE ventilation_source(stay_id, starttime, endtime, ventilation_status) AS
                    VALUES ('1','2000-01-01 00:05:00','2000-01-01 00:20:00','InvasiveVent');
                CREATE TABLE inputevents_source(stay_id, itemid, rate, rateuom, patientweight,
                                               statusdescription, starttime, endtime, storetime) AS
                    VALUES ('1',221906,0.1,'mcg/kg/min',75,'Stopped','2000-01-01 00:00:00',
                            '2000-01-01 01:00:00','2000-01-01 00:01:00');
                CREATE TABLE outputevents_source(stay_id, itemid, charttime, storetime, value) AS VALUES
                    ('1',226559,'2000-01-01 01:00:00','2000-01-01 02:00:00',100),
                    ('1',227488,'2000-01-01 01:00:00','2000-01-01 02:00:00',20),
                    ('1',226559,'2000-01-01 01:00:00','2000-01-01 02:00:00',-50);
                CREATE TABLE chartevents_source AS
                    SELECT '1' AS stay_id, itemid, valuenum, value,
                        timestamp '2000-01-01' + t * interval '1 second' AS charttime, charttime AS storetime
                    FROM (VALUES
                        (223761,98.6,'',60), (223762,37.5,'',3700),
                        (220179,90,'',7200), (220180,50,'',7200), (220181,70,'',10800),
                        (220045,70,'',900), (220045,95,'',18000),
                        (220739,4,'',600), (223901,6,'',600), (223900,1,'No Response-ETT',600),
                        (226732,NULL,'Endotracheal tube',600),
                        (223835,40,'',0), (223835,100,'',601)
                    ) AS r(itemid, valuenum, value, t);
                CREATE TABLE labevents_source AS
                    SELECT '2' AS subject_id, '3' AS hadm_id, itemid, specimen_id, valuenum, value,
                        timestamp '2000-01-01' + t * interval '1 second' AS charttime,
                        timestamp '2000-01-01' + s * interval '1 second' AS storetime
                    FROM (VALUES
                        (52033,1,NULL,'ART.',600,3700), (52033,2,NULL,'VEN.',600,600),
                        (50821,1,90,'',600,1000), (50821,2,42,'',600,1000),
                        (50818,1,40,'',600,1000), (50818,2,48,'',600,1000),
                        (50816,1,0.6,'',600,7500), (50912,3,1.2,'',60,7400),
                        (50885,3,2,'',60,NULL), (51265,3,125,'',60,7400),
                        (50893,4,9,'',3700,60)
                    ) AS r(itemid, specimen_id, valuenum, value, t, s);
            """)
            # Match the CSV reader, which defers type conversion to each source query.
            for (name,) in c.execute("SHOW TABLES").fetchall():
                c.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT COLUMNS(*)::varchar FROM {name}")
            result = mimic_hourly.assemble(c)

        raw, x = result["raw"][0], result["x"][0]
        self.assertEqual(result["fu"].tolist(), [5.5])
        self.assertEqual(result["first"].tolist(), [0.25])
        self.assertTrue(np.isnan(x[5:]).all())
        np.testing.assert_allclose(x[:2, 6], [37, 37.5])
        np.testing.assert_allclose(raw[0, [9, 10, 16, 18, 31]], [90, 40, 125, 1.2, 2])
        self.assertTrue(np.isnan(x[0, [9, 10, 16, 18]]).all())
        self.assertTrue(np.isnan(x[:, 31]).all())
        self.assertEqual(x[1, 22], 9)
        np.testing.assert_allclose(x[2, [16, 18]], [125, 1.2])
        np.testing.assert_allclose(x[1, [9, 10]], [90, 40])
        self.assertEqual(raw[0, 11], 150)
        np.testing.assert_allclose(x[1:3, 11], [225, 150])
        self.assertEqual(result["resp"][0, 0], 3)
        self.assertEqual(result["resp_available"][0, :4].tolist(), [0, 2, 3, 3])
        self.assertEqual(x[0, 7], 11)
        self.assertEqual(result["cns"][0, 0], 0)
        self.assertEqual(result["cns_available"][0, 0], 0)
        for key in ("cv", "cv_available"):
            self.assertEqual(result[key][0, :4].tolist(), [3, 0, 1, 0])
        self.assertTrue(np.isnan(x[1:, 35]).all())
        self.assertEqual(sorted(result["urine"].vol), [-20, 100])
        packet, features, first = prepare.assemble("mimic", result)
        self.assertEqual(features[0, 0, 16], 125)
        self.assertTrue(np.isnan(features[0, 2, 16]))
        self.assertEqual(features[0, 2, 36], 80)
        self.assertEqual(first.loc[0, "bilirubin_total"], 2)
        self.assertEqual(packet["sofa"][0, 0].tolist(), [3, 1, 2, 3, 0, 1])
        self.assertEqual(packet["trend_sofa"][0, 0].tolist(), [0, 1, 0, 3, 0, 0])

    def test_mimic_oxygen_pair_boundaries(self):
        import duckdb

        with duckdb.connect() as c:
            c.execute("""
                CREATE TABLE lab(pos,item,specimen,t,recorded,num,last) AS VALUES
                    (0,50821,1,14400,14401,80,259200),
                    (0,50821,2,14401,14402,80,259200),
                    (0,50821,3,20000,20001,90,259200),
                    (0,50821,4,22100,22100,99,259200);
                CREATE TABLE arterial(pos,specimen,classified) AS VALUES
                    (0,1,14400),(0,2,14401),(0,3,20000);
                CREATE TABLE fio(pos,specimen,t,recorded,num) AS VALUES (0,3,20000,22000,0.6);
                CREATE TABLE chart(pos,itemid,at_sec,store_sec,num) AS VALUES
                    (0,223835,0,0,40),(0,223835,15000,15000,30),(0,223835,20001,20001,100);
            """)
            mimic_sofa.blood_gas(c)
            measured = c.execute("SELECT specimen,h,ratio FROM pairs WHERE NOT signed ORDER BY specimen")
            self.assertEqual(measured.fetchall(), [(1, 4, 200.), (3, 5, 150.)])
            released = c.execute("SELECT h,ratio FROM pairs WHERE signed AND specimen=3 ORDER BY h")
            self.assertEqual(released.fetchall(), [(5, 300.), (6, 150.)])

    def test_mimic_dose_boundaries(self):
        import duckdb

        with duckdb.connect() as c:
            c.execute("""CREATE TEMP TABLE dose(pos,itemid,rate,rateuom,patientweight,statusdescription,
                   a,b,store_sec,last) AS VALUES
                   (0,221906,0.1,'mcg/kg/min',75,'Stopped',0,3600,60,259200),
                   (0,221906,0.2,'mcg/kg/min',75,'Stopped',3600,7200,7300,259200),
                   (0,221906,0.9,'mcg/kg/min',75,'Bolus',10790,10820,10790,259200),
                   (0,221906,0.1,'mg/kg/min',1,'Stopped',13300,14400,13400,259200),
                   (0,221906,0.0002,'mg/kg/min',75,'Stopped',15000,18200,15001,259200),
                   (0,221662,75,'mcg/kg/min',75,'Stopped',18200,21600,19000,259200),
                   (0,221662,0,'mcg/kg/min',75,'Stopped',21600,25200,23000,259200)""")
            raw = np.full((1, 72, 38), np.nan)
            pressure = np.full((1, 72), 69)
            result = mimic_sofa.medication(c, {False: pressure, True: pressure}, raw, raw.copy())
        self.assertEqual(result["cv"][0, :7].tolist(), [3, 4, 4, 3, 4, 4, 1])
        self.assertEqual(result["cv_available"][0, :7].tolist(), [3, 1, 4, 3, 4, 1, 1])
