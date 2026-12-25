"""Extract two hourly eICU streams for all infection-screened candidates."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import ORIG38
from .eicu_events import (
    HOURS, Timeline, anchor_parts, cns_score, cv_score, drugs, events, ff,
    scatter, score_gcs, vent_grid, ventilation_masks,
)
from .eicu_oxygen import pair_resp


AGG = {
    **{k: "mean" for k in ["sodium", "potassium", "chloride", "pco2"]},
    **{k: "min" for k in ["sbp", "dbp", "map", "spo2", "po2", "ph", "pao2fio2", "platelet", "hemoglobin", "hematocrit", "bicarbonate", "gcs"]},
    **{k: "max" for k in ["hr", "rr", "temp", "lactate", "creatinine", "bun", "bilirubin_total", "alt", "ast", "wbc", "pt", "ptt", "inr", "glucose", "aniongap", "calcium", "fio2", "orig_dobutamine", "orig_dopamine", "orig_epinephrine", "orig_norepinephrine", "orig_vent"]},
    "orig_urineoutput": "sum",
}

RANGE_LIMITS = {
    "hr": (0, 300), "sbp": (1, 400), "dbp": (1, 300), "map": (1, 300), "rr": (0, 100),
    "spo2": (0, 100), "temp": (20, 45), "fio2": (21, 100), "po2": (0, 1000), "pco2": (0, 500),
    "ph": (6.5, 8.5), "sodium": (100, 180), "potassium": (0, 15), "chloride": (50, 150),
    "bicarbonate": (0, 60), "glucose": (0, 2000), "creatinine": (0, 20), "bun": (0, 200),
    "lactate": (0, 30), "bilirubin_total": (0, 60), "aniongap": (0, 100), "calcium": (0, 20),
    "alt": (0, 5000), "ast": (0, 5000), "wbc": (0, 200), "platelet": (0, 2000),
    "hemoglobin": (0, 30), "hematocrit": (0, 100), "pt": (0, 200), "ptt": (0, 200), "inr": (0, 20),
}

LAB_MAP = {
    "pH": "ph",
    "paO2": "po2",
    "paCO2": "pco2",
    "FiO2": "fio2",
    "lactate": "lactate",
    "WBC x 1000": "wbc",
    "Hgb": "hemoglobin",
    "Hct": "hematocrit",
    "platelets x 1000": "platelet",
    "BUN": "bun",
    "creatinine": "creatinine",
    "sodium": "sodium",
    "potassium": "potassium",
    "chloride": "chloride",
    "calcium": "calcium",
    "anion gap": "aniongap",
    "bicarbonate": "bicarbonate",
    "HCO3": "bicarbonate",
    "glucose": "glucose",
    "bedside glucose": "glucose",
    "PT": "pt",
    "PTT": "ptt",
    "PT - INR": "inr",
    "ALT (SGPT)": "alt",
    "AST (SGOT)": "ast",
    "total bilirubin": "bilirubin_total",
}

INFECTION_RE = re.compile(
    r"sepsis|septic|pneumonia|infect|abscess|bacteremia|meningitis|endocarditis|peritonitis|cholangitis|\buti\b|urinary tract",
    re.IGNORECASE,
)


def candidates(db_root: Path, chunk_size: int) -> pd.DataFrame:
    patient = pd.read_csv(db_root / "patient.csv.gz", compression="gzip", low_memory=False)
    patient["age_num"] = pd.to_numeric(patient["age"].replace({"> 89": "90"}), errors="coerce")
    cohort = patient[
        (patient["age_num"] >= 18)
        & (pd.to_numeric(patient["unitdischargeoffset"], errors="coerce") >= 48 * 60)
        & patient["unittype"].astype(str).str.contains("ICU", case=False, na=False)
    ].copy()
    cohort["unitvisitnumber_num"] = pd.to_numeric(cohort["unitvisitnumber"], errors="coerce").fillna(9999)
    cohort = cohort.sort_values(
        ["uniquepid", "hospitaldischargeyear", "patienthealthsystemstayid", "unitvisitnumber_num", "hospitaladmitoffset"],
        ascending=[True, True, True, True, False],
    )
    cohort = cohort.groupby("uniquepid", as_index=False).head(1).sort_values("patientunitstayid")
    ids = set(cohort.patientunitstayid)
    matched = set(cohort.loc[cohort.apacheadmissiondx.astype(str).str.contains(INFECTION_RE), "patientunitstayid"])
    for table, cols, text_cols in [
        ("admissionDx", ["patientunitstayid", "admitdxpath"], ["admitdxpath"]),
        ("diagnosis", ["patientunitstayid", "diagnosisstring", "icd9code"], ["diagnosisstring", "icd9code"]),
        ("treatment", ["patientunitstayid", "treatmentstring"], ["treatmentstring"]),
    ]:
        path = db_root / f"{table}.csv.gz"
        for chunk in pd.read_csv(path, compression="gzip", usecols=cols, chunksize=chunk_size, low_memory=False):
            chunk = chunk[chunk["patientunitstayid"].isin(ids)].copy()
            if chunk.empty:
                continue
            text = chunk[text_cols].astype(str).fillna("").agg(" ".join, axis=1)
            matched.update(chunk.loc[text.str.contains(INFECTION_RE), "patientunitstayid"])
    micro = pd.read_csv(db_root / "microLab.csv.gz", usecols=["patientunitstayid"])
    matched.update(micro.patientunitstayid)
    selected = cohort.loc[cohort.patientunitstayid.isin(matched), ["patientunitstayid", "unitdischargeoffset"]].copy()
    selected["idx"] = np.arange(len(selected), dtype=np.int32)
    return selected


def parse_numeric_text(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace("%", "", regex=False)
    text = text.str.extract(r"([-+]?\d*\.?\d+)", expand=False)
    return pd.to_numeric(text, errors="coerce")


def vitals(con, raw, x):
    """Preserve the minute of the earliest tied minimum SpO2, even in a partial bin."""
    periodic = con.execute("""
        SELECT idx, floor(observationoffset / 60.0)::INTEGER AS h,
               max(heartrate) AS hr, min(systemicsystolic) AS sbp, min(systemicdiastolic) AS dbp,
               min(systemicmean) AS map, max(respiration) AS rr, min(sao2) AS spo2,
               max(temperature) AS temp,
               arg_min(observationoffset, struct_pack(s:=sao2, t:=observationoffset))
                   FILTER (WHERE sao2 IS NOT NULL) AS spo_time
        FROM vitalPeriodic JOIN cohort USING (patientunitstayid)
        WHERE observationoffset >= 0 AND observationoffset < least(unitdischargeoffset, 4320)
        GROUP BY idx, h
    """).df()
    aperiodic = con.execute("""
        SELECT idx, floor(observationoffset / 60.0)::INTEGER AS h, min(noninvasivesystolic) AS sbp,
               min(noninvasivediastolic) AS dbp, min(noninvasivemean) AS map
        FROM vitalAperiodic JOIN cohort USING (patientunitstayid)
        WHERE observationoffset >= 0 AND observationoffset < least(unitdischargeoffset, 4320)
        GROUP BY idx, h
    """).df()
    for j, name in enumerate(ORIG38[:7]):
        low, high = RANGE_LIMITS[name]
        for frame in (periodic, aperiodic):
            if name in frame:
                values = frame[name].where(frame[name].between(low, high))
                grid = scatter(len(raw), frame.idx, frame.h, values, AGG[name])
                raw[:, :, j] = np.fmin(raw[:, :, j], grid)
    x[:, :, :7] = raw[:, :, :7]
    sat = periodic.loc[periodic.spo2.between(0, 100), ["idx", "spo_time", "spo2"]]
    return sat.rename(columns={"idx": "pos", "spo_time": "t", "spo2": "num"})


def temperatures(nurse, cutoff, raw, x):
    rows = nurse[nurse.label.eq("temperature") & nurse.sublabel.str.contains(r"\([cf]\)", na=False)]
    value = parse_numeric_text(rows.val)
    fahrenheit = rows.sublabel.str.contains("(f)", regex=False)
    temp = np.where(fahrenheit, (value - 32.) / 1.8, value)
    temp[(temp < 20) | (temp > 45)] = np.nan
    before_discharge = rows.available < cutoff[rows.idx]
    manual = scatter(len(raw), rows.idx, rows.t // 60, temp)
    delayed = scatter(len(raw), rows.idx, rows.available // 60, np.where(before_discharge, temp, np.nan))
    raw[:, :, 6] = np.fmax(raw[:, :, 6], manual)
    x[:, :, 6] = np.fmax(x[:, :, 6], delayed)


def lab_events(labs, cutoff, raw, x):
    """Build both clocks. The common packet builder selects measured platelets."""
    labs = labs.loc[(labs.t >= 0) & (labs.t < np.minimum(4320, cutoff[labs.pos]))].copy()
    labs["feature"] = labs.labname.map(LAB_MAP)
    labs.loc[labs.feature.eq("fio2") & labs.num.le(1), "num"] *= 100.
    labs["available"] = np.fmax(labs.t.astype(float), labs.recorded.astype(float))
    keys = ["pos", "t", "available", "num"]
    gases = {key: labs[keys].iloc[:0] for key in ("fio2", "po2")}
    for feature, rows in labs.groupby("feature", sort=False):
        lo, hi = RANGE_LIMITS[feature]
        obs = rows.loc[rows.num.between(lo, hi), keys]
        if feature in gases:
            gases[feature] = obs
        if feature == "fio2":
            continue
        col = ORIG38.index(feature)
        raw[:, :, col] = scatter(len(raw), obs.pos, obs.t // 60, obs.num, AGG[feature])
        released = obs.loc[obs.available < cutoff[obs.pos]]
        x[:, :, col] = scatter(len(raw), released.pos, released.available // 60, released.num, AGG[feature])
    return gases


def oxygen_events(gases, chart):
    chart = chart.loc[chart.label.str.contains("fio2|o2 percentage|lpm o2|oxygen flow")].copy()
    value = parse_numeric_text(chart.val)
    oxygen = chart.label.str.contains("fio2|o2 percentage", regex=True)
    flow = chart.label.str.contains("lpm o2|oxygen flow", regex=True)
    fractional = np.where(value <= 1., value * 100., value)
    flow_fio = np.select([value >= x for x in [10, 8, 6, 5, 4, 3, 2, 1]],
                         [90, 80, 60, 45, 36, 32, 28, 24], np.nan)
    num = np.fmax(np.where(oxygen, fractional, np.nan), np.where(flow, flow_fio, np.nan))
    chart["num"] = num
    valid = chart.loc[chart.num.between(21, 100), ["idx", "t", "available", "num"]].rename(columns={"idx": "pos"})
    return pd.concat([gases["fio2"], valid], ignore_index=True), gases["po2"]


def urine_events(con):
    # Distinct collection, recording, source path and amount tuples.
    return con.execute(r"""
        SELECT pos, t / 60.0 AS t, recorded / 60.0 AS available, vol
        FROM (
            SELECT DISTINCT idx AS pos, intakeoutputoffset AS t, intakeoutputentryoffset AS recorded,
                   lower(trim(cellpath)) AS source_path, try_cast(cellvaluenumeric AS DOUBLE) AS vol
            FROM intakeOutput JOIN cohort USING (patientunitstayid)
            WHERE intakeoutputoffset >= 0 AND intakeoutputoffset < least(4320, unitdischargeoffset)
              AND (regexp_matches(lower(celllabel), 'urine|foley') OR regexp_matches(lower(cellpath), 'urine|foley'))
              AND regexp_matches(lower(cellpath), 'output \(ml\)')
              AND NOT regexp_matches(lower(cellpath), 'count|occurrence|stool|incontinen|or urine|irrigat|dialys')
              AND try_cast(cellvaluenumeric AS DOUBLE) BETWEEN 0 AND 5000
        )
    """).df()


def hourly(con, table):
    con.register("cohort", table)
    ids = table.patientunitstayid.to_numpy(int)
    cutoff = table.unitdischargeoffset.to_numpy(int)
    raw = np.full((len(ids), HOURS, len(ORIG38)), np.nan, dtype=np.float32)
    x = raw.copy()
    sat = vitals(con, raw, x)

    def read(name, t, fields, condition="true", entry=None):
        return con.execute(f"""
            SELECT idx, {t}::INTEGER AS t, greatest({t}, {entry or t})::INTEGER AS available, {fields}
            FROM {name} JOIN cohort USING (patientunitstayid)
            WHERE {t} >= 0 AND {t} < least(unitdischargeoffset, 4320) AND {condition}
        """).df()

    infusion = read("infusionDrug", "infusionoffset", "lower(trim(drugname)) AS drug, drugrate, infusionrate",
                    "regexp_matches(lower(drugname), 'dobutamine|dopamine|epinephrine|epinepherine|levophed')")
    raw[:, :, 32:36], x[:, :, 32:36] = drugs(infusion, cutoff)
    cv = cv_score(raw[:, :, 32:36], ff(raw[:, :, 3], 80.))
    del infusion

    care = read("respiratoryCare", "respcarestatusoffset",
                "lower(trim(airwaytype)) AS airway, ventstartoffset AS vstart, ventendoffset AS vend")
    rt = read("respiratoryCharting", "respchartoffset",
              "lower(trim(respchartvaluelabel)) AS label, lower(trim(respchartvalue::VARCHAR)) AS val",
              "regexp_matches(lower(respchartvaluelabel), "
              "'vent|peep|cpap|tidal volume|mean airway pressure|adult con setting|niv setting|secured at-ett|"
              "o2 device|oxygen delivery|endotracheal|tracheostomy|tube size|fio2|o2 percentage|lpm o2|oxygen flow')",
              "respchartentryoffset")
    notes = read("physicalExam", "physicalexamoffset", "lower(trim(physicalexampath)) AS label",
                 "regexp_matches(lower(physicalexampath), 'intuba|extubat|endotracheal|airway|tracheostomy|gcs|glasgow')")
    tx = read("treatment", "treatmentoffset", "lower(trim(treatmentstring)) AS label",
              "regexp_matches(lower(treatmentstring), 'intuba|extubat|endotracheal|mechanical ventilation|tracheostomy|airway management')")
    airway, supports = events(cutoff, care, rt, notes, tx)
    air, support = Timeline(airway), Timeline(supports)
    seen, visible = ventilation_masks(rt, care, cutoff)
    raw[:, :, 37] = vent_grid(air, support, supports, cutoff, seen, False)
    x[:, :, 37] = vent_grid(air, support, supports, cutoff, visible, True)
    del care, tx, supports, seen, visible

    labs = con.execute("""
        SELECT idx AS pos, labresultoffset AS t, labresultrevisedoffset AS recorded, labname,
               try_cast(labresult AS DOUBLE) AS num
        FROM lab JOIN cohort USING (patientunitstayid)
        WHERE labresultoffset >= 0 AND labresultoffset < least(unitdischargeoffset, 4320)
          AND labname IN (SELECT unnest(?))
    """, [list(LAB_MAP)]).df()
    gases = lab_events(labs, cutoff, raw, x)
    fio, po = oxygen_events(gases, rt)
    del rt, labs, gases
    resp, raw[:, :, 11], x[:, :, 11] = pair_resp(fio, po, sat, cutoff, air, support)
    del air, support, fio, po, sat

    nurse = read("nurseCharting", "nursingchartoffset",
                 "lower(trim(nursingchartcelltypevallabel)) AS label, "
                 "lower(trim(nursingchartcelltypevalname)) AS sublabel, lower(trim(nursingchartvalue::VARCHAR)) AS val",
                 "regexp_matches(lower(nursingchartcelltypevallabel), 'glasgow|^temperature$')",
                 "nursingchartentryoffset")
    temperatures(nurse, cutoff, raw, x)
    anchor, parts = anchor_parts(nurse, notes)
    raw[:, :, 7] = score_gcs(anchor, parts, airway, cutoff, False)
    x[:, :, 7] = score_gcs(anchor, parts, airway, cutoff, True)
    cns = cns_score(raw[:, :, 7])
    del nurse, notes, airway, anchor, parts

    urine = urine_events(con)
    raw[:, :, 36] = scatter(len(ids), urine.pos, np.floor(urine.t), urine.vol, "sum")
    # The common builder bins released urine and screens the full candidate pool.
    fu = cutoff / 60.
    x[np.arange(1, HOURS + 1) > fu[:, None]] = np.nan
    return dict(ids=ids, fu=fu, raw=raw, x=x, resp=resp, cv=cv, cns=cns, urine=urine)


def extract(args):
    import duckdb

    table = candidates(args.db_root, args.chunk_size)
    config = {"threads": 2, "memory_limit": "3GB", "temp_directory": str(args.work / "tmp")}
    with duckdb.connect(config=config) as con:
        for name in ("vitalPeriodic", "vitalAperiodic", "infusionDrug", "respiratoryCare", "respiratoryCharting",
                     "physicalExam", "treatment", "lab", "nurseCharting", "intakeOutput"):
            path = (args.db_root / f"{name}.csv.gz").as_posix().replace("'", "''")
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_csv_auto('{path}', strict_mode=false)")
        return hourly(con, table)


def filter_sofa_cohort(
    cohort: pd.DataFrame,
    features: pd.DataFrame,
    sofa: pd.DataFrame,
    min_sofa: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep only stays with total SOFA >= min_sofa within actual ICU follow-up hours."""
    followup_hours = (
        pd.to_numeric(cohort.set_index("patientunitstayid")["unitdischargeoffset"], errors="coerce") / 60.0
    ).clip(upper=float(HOURS))
    valid_hours = sofa["hour"] < sofa["stay_id"].map(followup_hours).fillna(float(HOURS))
    max_sofa = sofa.loc[valid_hours].groupby("stay_id")["sofa_total"].max()
    keep_ids = set(max_sofa[max_sofa >= min_sofa].index.astype(int))
    cohort_out = cohort[cohort["patientunitstayid"].astype(int).isin(keep_ids)].sort_values("patientunitstayid").copy()
    features_out = features[features["stay_id"].astype(int).isin(keep_ids)].sort_values(["stay_id", "hour"]).copy()
    sofa_out = sofa[sofa["stay_id"].astype(int).isin(keep_ids)].sort_values(["stay_id", "hour"]).copy()
    return cohort_out, features_out, sofa_out
