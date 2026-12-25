"""MIMIC-IV cardiovascular, respiratory and neurologic assessments on two clocks."""
import numpy as np
import pandas as pd

from .mimic_mapping import DRUGS


def forward(x, initial=0):
    return pd.DataFrame(x).ffill(axis=1).fillna(initial).to_numpy()


def reduce_hours(pos, hour, values, n, op=np.fmin):
    result = np.full((n, 72), np.nan)
    pos, hour, values = (np.asarray(v) for v in (pos, hour, values))
    ok = (hour >= 0) & (hour < 72) & np.isfinite(values)
    op.at(result, (pos[ok].astype(int), hour[ok].astype(int)), values[ok])
    return result


def cv_score(rates, pressure):
    dobu, dopa, epi, norepi = np.moveaxis(rates, -1, 0)
    return np.select([(norepi > .1) | (epi > .1) | (dopa > 15),
                      (norepi > 0) | (epi > 0) | (dopa > 5),
                      (dobu > 0) | (dopa > 0), pressure < 70],
                     [4, 3, 2, 1], 0).astype("i1")


def medication(c, bp, raw, x):
    # Official MIMIC treatment SQL filters item ids, not bolus or rate magnitude.
    # Apply the frozen preprocessing caps only to model evidence and LR.
    c.execute("""CREATE TEMP TABLE clean_dose AS
        SELECT *, CASE WHEN rateuom='mg/kg/min' AND itemid=221906 AND patientweight<>1
                    THEN rate*1000 ELSE rate END AS normalized,
               CASE WHEN itemid IN (221653,221662) THEN 50 ELSE 10 END AS input_cap
        FROM dose""")
    bad = c.execute("""SELECT count(*) FROM clean_dose WHERE b<=a OR b IS NULL OR rate IS NULL
        OR rate<0 OR rateuom NOT IN ('mcg/kg/min','mg/kg/min') OR rateuom IS NULL
        OR statusdescription IS NULL OR statusdescription NOT IN
            ('Stopped','ChangeDose/Rate','FinishedRunning','Paused','Bolus')""").fetchone()[0]
    if bad:
        raise ValueError("Unexpected treatment statuses or rates require adjudication")
    d = c.execute("""SELECT pos, itemid, (h-1) AS hour,
                max(normalized) AS measured,
                max(normalized) FILTER(WHERE normalized<=input_cap AND store_sec<h*3600) AS available
            FROM clean_dose JOIN range(1,73) bins(h) ON a<h*3600 AND h*3600<=b
            WHERE h*3600<=last GROUP BY pos,itemid,h""").df()
    ix = pd.Index(DRUGS).get_indexer(d.itemid)
    result = {}
    for visible, key, column, out in [(False, "cv", "measured", raw),
                                      (True, "cv_available", "available", x)]:
        values = np.full((*x.shape[:2], 4), np.nan)
        values[d.pos, d.hour, ix] = d[column].to_numpy(dtype=float, na_value=np.nan)
        out[:, :, 32:36] = values
        result[key] = cv_score(values, bp[visible])
    return result


def ventilation(c, raw, x):
    """The retrospective MIT intervals are never joined into model inputs."""
    c.execute("""CREATE TEMP TABLE invasive AS
        SELECT pos,date_diff('second',intime,starttime::timestamp) AS a,
               date_diff('second',intime,endtime::timestamp) AS b
        FROM ventilation_source JOIN stay USING(stay_id)
        WHERE ventilation_status='InvasiveVent' AND starttime::timestamp<endtime::timestamp""")
    # Mirror MIT ventilation.sql categories on directly observed device and mode.
    # Do not attach an arbitrary 14 hours to an isolated setting. For as-of scoring,
    # a later recorded setting may confirm a span only once it has been released.
    c.execute("""CREATE TEMP TABLE status_events AS
        SELECT pos, at_sec AS t, greatest(at_sec,store_sec) AS ready,last,
        CASE WHEN itemid=226732 AND textval IN ('Tracheostomy tube','Trach mask') THEN 0
             WHEN (itemid=226732 AND textval='Endotracheal tube')
              OR (itemid=223849 AND textval IN ('(S) CMV','APRV','APRV/Biphasic+ApnPress','APRV/Biphasic+ApnVol',
              'APV (cmv)','Ambient','Apnea Ventilation','CMV','CMV/ASSIST','CMV/ASSIST/AutoFlow',
              'CMV/AutoFlow','CPAP/PPS','CPAP/PSV','CPAP/PSV+Apn TCPL','CPAP/PSV+ApnPres',
              'CPAP/PSV+ApnVol','MMV','MMV/AutoFlow','MMV/PSV','MMV/PSV/AutoFlow','P-CMV',
              'PCV+','PCV+/PSV','PCV+Assist','PRES/AC','PRVC/AC','PRVC/SIMV','PSV/SBT',
              'SIMV','SIMV/AutoFlow','SIMV/PRES','SIMV/PSV','SIMV/PSV/AutoFlow','SIMV/VOL',
              'SYNCHRON MASTER','SYNCHRON SLAVE','VOL/AC'))
              OR (itemid=229314 AND textval IN ('APRV','APV (cmv)','Ambient','(S) CMV','P-CMV',
              'SIMV','APV (simv)','P-SIMV','VS','ASV')) THEN 1
             WHEN (itemid=226732 AND textval IN ('Bipap mask','CPAP mask','High flow nasal cannula',
             'Non-rebreather','Face tent','Aerosol-cool','Venti mask','Medium conc mask','Ultrasonic neb',
             'Vapomist','Oxymizer','High flow neb','Nasal cannula','None'))
              OR (itemid=229314 AND textval IN ('DuoPaP','NIV','NIV-ST')) THEN 2 END AS code
        FROM chart WHERE itemid IN (226732,223849,229314) AND store_sec IS NOT NULL AND code IS NOT NULL""")
    for visible, out in [(False, raw), (True, x)]:
        cond = "WHERE ready<(t//3600+1)*3600" if visible else ""
        df = c.execute(f"""SELECT pos,t//3600 AS h,(min(code)=1)::integer AS on_vent
                          FROM status_events {cond} GROUP BY pos,t""").df()
        out[:, :, 37] = reduce_hours(df.pos, df.h, df.on_vent, len(x), np.fmax)


def blood_gas(c):
    # Same-specimen FiO2 is preferred only after it is known. Eligible chart FiO2
    # must precede the arterial draw, never the later result time.
    c.execute("""CREATE TEMP TABLE gases AS
        SELECT l.pos,l.t,l.specimen,l.num AS po,l.last,CASE WHEN l.recorded IS NOT NULL AND
                    a.classified IS NOT NULL THEN greatest(l.t,l.recorded,a.classified) END AS ready
        FROM lab l JOIN arterial a USING(pos,specimen)
        WHERE item=50821 AND num>0 AND num<=1000""")
    assert c.execute("SELECT count(*)-count(distinct(pos,specimen)) FROM gases").fetchone()[0] == 0
    c.execute("""CREATE TEMP TABLE settings AS
        SELECT pos,specimen,t,CASE WHEN recorded IS NOT NULL THEN greatest(t,recorded) END AS ready,
               CASE WHEN num>0.2 AND num<=1 THEN num*100 WHEN num>20 AND num<=100 THEN num END AS fio2
        FROM fio WHERE fio2 IS NOT NULL
        UNION ALL
        SELECT pos,NULL::bigint,at_sec,CASE WHEN store_sec IS NOT NULL THEN greatest(at_sec,store_sec) END,
               CASE WHEN num>0.2 AND num<=1 THEN num*100 WHEN num>=20 AND num<=100 THEN num END AS fio2
        FROM chart WHERE itemid=223835 AND fio2 IS NOT NULL""")
    c.execute("""CREATE TEMP TABLE pairings AS
        SELECT g.*, f.specimen IS NOT NULL AS same_specimen, f.fio2, f.t AS setting_time,
               CASE WHEN g.ready IS NOT NULL AND f.ready IS NOT NULL THEN
                    greatest(g.ready,f.ready) END AS known,
               CASE WHEN f.specimen IS NOT NULL THEN 300000 ELSE f.t END+f.fio2/1000 AS priority
        FROM gases g JOIN settings f ON g.pos=f.pos AND
            ((g.specimen=f.specimen AND f.t<=g.t) OR (f.specimen IS NULL AND f.t BETWEEN g.t-14400 AND g.t))""")
    c.execute("""CREATE TEMP TABLE pairs AS
        WITH best AS (
            SELECT *,known//3600 AS h FROM pairings WHERE known<last
            QUALIFY row_number() OVER (PARTITION BY pos,specimen,h ORDER BY priority DESC)=1
        ), updates AS (
            SELECT *,max(priority) OVER (PARTITION BY pos,specimen ORDER BY h
               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS previous FROM best
        )
        SELECT pos,t,specimen,setting_time,t//3600 AS h,100.*po/fio2 AS ratio,
            same_specimen,false AS signed,false AS revised FROM pairings
        QUALIFY row_number() OVER (PARTITION BY pos,specimen ORDER BY priority DESC)=1
        UNION ALL
        SELECT pos,t,specimen,setting_time,h,100.*po/fio2 AS ratio,same_specimen,true,
               previous IS NOT NULL FROM updates WHERE previous IS NULL OR priority>previous""")


def assessments(c):
    c.execute("""CREATE TEMP TABLE gc AS
        SELECT pos, at_sec AS t, CASE WHEN store_sec IS NOT NULL THEN greatest(at_sec,store_sec) END AS ready,
            last,itemid,num,coalesce(itemid=223900 AND lower(textval)='no response-ett',false) AS ett
        FROM chart WHERE (itemid=220739 AND num BETWEEN 1 AND 4) OR (itemid=223901 AND num BETWEEN 1 AND 6)
             OR (itemid=223900 AND num BETWEEN 1 AND 5)""")
    c.execute("""CREATE TEMP TABLE observations AS
        SELECT *,false AS signed,t AS at_time FROM gc
        UNION ALL SELECT *,true AS signed,ready AS at_time FROM gc WHERE ready<last""")
    # Only immediately preceding observations, not an unbounded component carry.
    c.execute("""CREATE TEMP TABLE gcs_anchors AS
        WITH requests AS (
            SELECT DISTINCT pos,t,at_time//3600 AS h,signed FROM observations
        )
        SELECT a.pos,a.t,a.h,a.signed,max(p.t) AS prior
        FROM requests a LEFT JOIN observations p ON p.pos=a.pos AND p.signed=a.signed
            AND p.t<a.t AND p.t>a.t-21600 AND p.at_time<(a.h+1)*3600
        GROUP BY a.pos,a.t,a.h,a.signed""")
    c.execute("""CREATE TEMP TABLE gcs_wide AS
        WITH requested AS (
            SELECT pos,t,h,signed FROM gcs_anchors
            UNION SELECT pos,prior,h,signed FROM gcs_anchors WHERE prior IS NOT NULL
        )
        SELECT a.pos,a.t,a.h,a.signed, max(num) FILTER(WHERE itemid=220739) AS eye,
               max(num) FILTER(WHERE itemid=223901) AS motor,
               max(num) FILTER(WHERE itemid=223900) AS verbal, bool_or(g.ett) AS ett
        FROM requested a JOIN observations g ON g.pos=a.pos AND g.t=a.t AND g.signed=a.signed
            AND g.at_time<(a.h+1)*3600
        GROUP BY a.pos,a.t,a.h,a.signed""")


def support(c):
    """Realized invasive status at clinical sampling vs evidence released at query."""
    c.execute("""CREATE TEMP TABLE need AS
        SELECT pos,t,h,signed FROM gcs_wide UNION SELECT pos,t,h,signed FROM pairs""")
    c.execute("""CREATE TEMP TABLE status AS
        WITH visible AS (
            SELECT n.pos,n.t,n.h,e.t AS at_time,(min(e.code)=1) AS invasive
            FROM need n JOIN status_events e ON e.pos=n.pos AND e.t BETWEEN n.t-50400 AND n.t+50400
              AND e.ready<(n.h+1)*3600 WHERE n.signed
            GROUP BY n.pos,n.t,n.h,e.t
        ), nearby AS (
            SELECT pos,t,h,max(at_time) FILTER(WHERE at_time<=t) AS prev,
                min(at_time) FILTER(WHERE at_time>=t) AS nxt,
                arg_max(invasive,at_time) FILTER(WHERE at_time<=t) AS prev_on,
                arg_min(invasive,at_time) FILTER(WHERE at_time>=t) AS next_on
            FROM visible GROUP BY pos,t,h
        )
        SELECT n.pos,n.t,n.h,n.signed,count(v.a)>0 AS active
        FROM need n LEFT JOIN invasive v ON n.pos=v.pos AND n.t BETWEEN v.a AND v.b
        WHERE NOT n.signed GROUP BY n.pos,n.t,n.h,n.signed
        UNION ALL
        SELECT n.pos,n.t,n.h,n.signed,coalesce(prev_on AND next_on AND nxt-prev<50400,false)
        FROM need n LEFT JOIN nearby USING(pos,t,h) WHERE n.signed""")
    assert c.execute("SELECT (SELECT count(*) FROM need)-(SELECT count(*) FROM status)").fetchone()[0] == 0


def gcs_score(g):
    return np.select([g < 6, g < 10, g < 13, g < 15], [4, 3, 2, 1], 0).astype("i1")


def assess_neurology(c, raw, x):
    result = {}
    data = c.execute("""WITH observed AS (
        SELECT *, (ett OR active) AS airway FROM gcs_wide JOIN status USING(pos,t,h,signed)
    )
    SELECT a.pos,a.h,a.signed,
           d.eye+d.motor+d.verbal AS observed_total,
           coalesce(d.eye,p.eye)+coalesce(d.motor,p.motor)
            +CASE WHEN d.airway THEN 5 ELSE coalesce(d.verbal,p.verbal) END AS adjusted
    FROM gcs_anchors a JOIN observed d USING(pos,t,h,signed)
    LEFT JOIN observed p ON p.pos=a.pos AND p.t=a.prior AND p.h=a.h AND p.signed=a.signed
                         AND p.airway=d.airway""").df()
    for signed, key, out in [(False, "cns", raw), (True, "cns_available", x)]:
        d = data.loc[data.signed == signed]
        out[:, :, 7] = reduce_hours(d.pos, d.h, d.observed_total, len(x))
        score = reduce_hours(d.pos, d.h, d.adjusted, len(x))
        result[key] = gcs_score(forward(score, 15))
    return result


def respiratory_score(pf, active):
    return np.select([(pf < 100) & active, (pf < 200) & active, pf < 300, pf < 400],
                     [4, 3, 2, 1], 0).astype("i1")


def assess_respiratory(c, raw, x):
    result = {}
    d = c.execute("SELECT * FROM pairs JOIN status USING(pos,t,h,signed)").df()
    for signed, key, out in [(False, "resp", raw), (True, "resp_available", x)]:
        tab = d.loc[d.signed == signed]
        pf = tab.ratio.to_numpy(float)
        out[:, :, 11] = reduce_hours(tab.pos, tab.h, np.clip(pf, 0, 1000), len(x))
        severity = respiratory_score(pf, tab.active.to_numpy(bool))
        hourly = reduce_hours(tab.pos, tab.h, severity, len(x), np.fmax)
        # No new pair -> retain the last scored assessment. Airway changes
        # alone may never reclassify an earlier blood gas.
        result[key] = forward(hourly).astype("i1")
    return result
