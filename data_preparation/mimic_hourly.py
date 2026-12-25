"""Build measured and released hourly MIMIC-IV arrays from authorized sources."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import mimic_sofa as sofa
from . import ORIG38
from .mimic_mapping import AGG_BY_FEATURE, DRUGS, ITEMID_MAP, RANGE_LIMITS, _resolve_csv, _resolve_dir


def register_sources(c, args):
    icu = _resolve_dir(args.db_root, ["icu", "mimic_icu"])
    hosp = _resolve_dir(args.db_root, ["hosp", "mimic_hosp", "mimic_core"])
    paths = {"cohort": args.cohort}
    for name in ("icustays", "chartevents", "inputevents", "outputevents"):
        paths[name] = _resolve_csv(icu, name)
    for name in ("admissions", "labevents"):
        paths[name] = _resolve_csv(hosp, name)
    for name in ("ventilation", "icustay_times"):
        path = Path(_resolve_csv(args.work, name))
        paths[name] = path if path.is_file() else _resolve_csv(args.db_root / "mimic_derived", name)

    # Keep text columns intact and cast only the fields used by each query.
    for name, path in paths.items():
        literal = Path(path).as_posix().replace("'", "''")
        c.execute(f"""CREATE TEMP VIEW {name}_source AS SELECT *
            FROM read_csv_auto('{literal}', header=true, all_varchar=true, parallel=false)""")


def cohort(c):
    c.execute("""CREATE TEMP TABLE stay AS
        WITH times AS (
            SELECT i.stay_id::bigint AS stay_id, i.subject_id, i.hadm_id, i.intime::timestamp AS intime,
                   least(i.outtime::timestamp, a.deathtime::timestamp) AS followup_end,
                   hr.intime_hr::timestamp AS first_hr
            FROM cohort_source k JOIN icustays_source i USING(stay_id)
            JOIN admissions_source a USING(hadm_id)
            LEFT JOIN icustay_times_source hr USING(stay_id)
        )
        SELECT (row_number() OVER (ORDER BY stay_id)-1)::integer AS pos, *,
               date_diff('second', intime, followup_end)/3600.0 AS fu,
               least(date_diff('second', intime, followup_end), 72*3600) AS last,
               greatest(0, date_diff('second', intime, first_hr)/3600.0) AS origin
        FROM times""")
    d = c.execute("SELECT stay_id, fu, origin FROM stay ORDER BY pos").df()
    if not d.stay_id.is_unique or len(d) != c.execute("SELECT count(*) FROM cohort_source").fetchone()[0]:
        raise ValueError("Expected one matching ICU admission per selected stay")
    return d.stay_id.to_numpy(), d.fu.to_numpy(), d.origin.to_numpy()


def events(c):
    items = {i for k, ids in ITEMID_MAP.items() if k != "urine_output" for i in ids}
    chart_items = tuple(sorted(i for i in items if i >= 100000))
    lab_items = tuple(sorted(i for i in items if i < 100000))
    c.execute(f"""CREATE TEMP TABLE chart AS
        SELECT pos, itemid::integer AS itemid, date_diff('second', intime, charttime::timestamp) AS at_sec,
               date_diff('second', intime, storetime::timestamp) AS store_sec,
               try_cast(valuenum AS double) AS num, value AS textval, last
        FROM chartevents_source JOIN stay USING(stay_id)
        WHERE itemid::integer IN {chart_items} AND at_sec>=0 AND at_sec<last""")
    c.execute(f"""CREATE TEMP TABLE lab AS
        SELECT pos, itemid::integer AS item, try_cast(specimen_id AS bigint) AS specimen,
               date_diff('second', intime, charttime::timestamp) AS t,
               date_diff('second', intime, storetime::timestamp) AS recorded,
               try_cast(valuenum AS double) AS num, upper(trim(value))='ART.' AS art, last
        FROM labevents_source JOIN stay USING(subject_id, hadm_id)
        WHERE itemid::integer IN {lab_items} AND t>=0 AND t<last""")
    c.execute("""CREATE TEMP VIEW fio AS SELECT * FROM lab WHERE item=50816 AND num IS NOT NULL""")
    c.execute("""CREATE TEMP TABLE arterial AS
        SELECT pos, specimen, min(greatest(t, recorded)) FILTER(WHERE recorded IS NOT NULL) AS classified
        FROM lab WHERE item=52033 AND art GROUP BY pos, specimen""")
    c.execute(f"""CREATE TEMP TABLE dose AS
        SELECT pos, itemid::integer AS itemid, rate::double AS rate, rateuom,
               patientweight::double AS patientweight, statusdescription,
               date_diff('second', intime, starttime::timestamp) AS a,
               date_diff('second', intime, endtime::timestamp) AS b,
               date_diff('second', intime, storetime::timestamp) AS store_sec, last
        FROM inputevents_source JOIN stay USING(stay_id)
        WHERE itemid::integer IN {tuple(DRUGS)} AND a<last AND b>0""")
    return c.execute(f"""SELECT pos, date_diff('second', intime, charttime::timestamp)/3600.0 AS t,
               date_diff('second', intime, storetime::timestamp)/3600.0 AS available,
               CASE WHEN itemid::integer=227488 THEN -abs(value::double) ELSE value::double END AS vol
        FROM outputevents_source JOIN stay USING(stay_id)
        WHERE itemid::integer IN {tuple(ITEMID_MAP['urine_output'])}
            AND (value::double>=0 OR itemid::integer=227488)""").df()


def ordinary(c, x, raw):
    """Only signed events enter x. The packet builder later replaces platelets with raw."""
    refs = []
    for j, name in enumerate(ORIG38[:32]):
        if name not in ("gcs", "pao2fio2"):
            for item in ITEMID_MAP[name]:
                refs.append((item, j, *RANGE_LIMITS[name], AGG_BY_FEATURE[name]))
    c.register("cfg", pd.DataFrame(refs, columns=["item", "j", "lo", "hi", "op"]))
    c.execute("""CREATE TEMP VIEW ordinary AS
        WITH source AS (
            SELECT pos,itemid AS item,at_sec AS t,store_sec AS signed_at,
                   CASE WHEN itemid IN (223761,223762) AND num>50 THEN (num-32)/1.8 ELSE num END AS num,last
            FROM chart
            UNION ALL
            SELECT pos,item,t,
                CASE WHEN item NOT IN (50818,50821) THEN recorded
                     WHEN classified IS NOT NULL AND recorded IS NOT NULL THEN greatest(classified,recorded)
                     END AS signed_at,num,last
            FROM lab LEFT JOIN arterial USING(pos,specimen)
            WHERE item NOT IN (50818,50821) OR arterial.specimen IS NOT NULL
        )
        SELECT pos,j,op,t,CASE WHEN signed_at IS NOT NULL THEN greatest(t,signed_at) END AS ready,num,last
        FROM source JOIN cfg USING(item) WHERE num BETWEEN lo AND hi""")
    bp = {}
    for available, clock, out in [(False, "t", raw), (True, "ready", x)]:
        tab = c.execute(f"""SELECT pos,j,({clock}//3600)::integer AS h,
                         CASE op WHEN 'max' THEN max(num) WHEN 'min' THEN min(num) ELSE avg(num) END AS v
                         FROM ordinary WHERE {clock}<last GROUP BY pos,j,h,op""").fetchnumpy()
        out[tab["pos"], tab["h"], tab["j"]] = tab["v"]
        pressure = []
        for j in (1, 2, 3):
            row = tab["j"] == j
            values = sofa.reduce_hours(tab["pos"][row], tab["h"][row], tab["v"][row], len(x))
            pressure.append(sofa.forward(values, np.nan))
        sbp, dbp, mp = pressure
        bp[available] = np.nan_to_num(np.where(np.isfinite(mp), mp, (sbp + 2 * dbp) / 3), nan=80.)
    c.unregister("cfg")
    return bp


def assemble(c):
    ids, fu, first = cohort(c)
    urine = events(c)
    x = np.full((len(ids), 72, 38), np.nan, dtype=np.float32)
    raw = x.copy()
    pressure = ordinary(c, x, raw)
    result = sofa.medication(c, pressure, raw, x)
    sofa.ventilation(c, raw, x)
    sofa.blood_gas(c)
    sofa.assessments(c)
    sofa.support(c)
    result.update(sofa.assess_neurology(c, raw, x))
    result.update(sofa.assess_respiratory(c, raw, x))
    incomplete = np.arange(1, 73) > fu[:, None]
    x[incomplete] = np.nan
    raw[incomplete] = np.nan
    result.update(ids=ids, fu=fu, x=x, raw=raw, urine=urine, first=first)
    return result


def extract(args):
    import duckdb

    with duckdb.connect(config={"threads": 3, "memory_limit": "5GB", "temp_directory": "",
                                "preserve_insertion_order": False}) as c:
        register_sources(c, args)
        return assemble(c)
