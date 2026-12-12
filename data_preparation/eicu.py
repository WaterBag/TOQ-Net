from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ORIG38 = [
    "hr", "sbp", "dbp", "map", "rr", "spo2", "temp", "gcs",
    "ph", "po2", "pco2", "pao2fio2", "lactate", "wbc", "hemoglobin", "hematocrit",
    "platelet", "bun", "creatinine", "sodium", "potassium", "chloride", "calcium",
    "aniongap", "bicarbonate", "glucose", "pt", "ptt", "inr", "alt", "ast",
    "bilirubin_total", "orig_dobutamine", "orig_dopamine", "orig_epinephrine",
    "orig_norepinephrine", "orig_urineoutput", "orig_vent",
]

ORGAN_NAMES = ["respiration", "coagulation", "liver", "cardiovascular", "cns", "renal"]
HOURS = 72
FIO2_BACKWARD_HOURS = 4
FIO2_FORWARD_HOURS = 0
SF_TO_PF_INTERCEPT = 64.0
SF_TO_PF_SLOPE = 0.84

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


def csv_path(db_root: Path, name: str) -> str:
    return (db_root / f"{name}.csv.gz").as_posix()


def read_patient_cohort(db_root: Path, out_dir: Path) -> pd.DataFrame:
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
    cohort.to_csv(out_dir / "eicu_candidate_first_icu_cohort.csv", index=False)
    return cohort


def infection_evidence(db_root: Path, cohort: pd.DataFrame, out_dir: Path, chunk_size: int) -> pd.DataFrame:
    ids = set(cohort["patientunitstayid"].astype(int))
    matches = []

    base = cohort[["patientunitstayid", "apacheadmissiondx"]].copy()
    text = base["apacheadmissiondx"].astype(str)
    hit = base[text.str.contains(INFECTION_RE, na=False)]
    if not hit.empty:
        hit = hit.rename(columns={"apacheadmissiondx": "text"})
        hit["source"] = "patient.apacheadmissiondx"
        matches.append(hit[["patientunitstayid", "source", "text"]])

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
            text = chunk[text_cols].astype(str).agg(" ".join, axis=1)
            hit = chunk[text.str.contains(INFECTION_RE, na=False)].copy()
            if hit.empty:
                continue
            hit["source"] = table
            hit["text"] = text.loc[hit.index]
            matches.append(hit[["patientunitstayid", "source", "text"]])

    micro = pd.read_csv(db_root / "microLab.csv.gz", compression="gzip", usecols=["patientunitstayid", "culturesite"], low_memory=False)
    micro = micro[micro["patientunitstayid"].isin(ids)].copy()
    if not micro.empty:
        micro["source"] = "microLab"
        micro["text"] = micro["culturesite"].astype(str)
        matches.append(micro[["patientunitstayid", "source", "text"]])

    out = pd.concat(matches, ignore_index=True).drop_duplicates() if matches else pd.DataFrame(columns=["patientunitstayid", "source", "text"])
    out.to_csv(out_dir / "eicu_infection_evidence_matches.csv", index=False)
    return out


def rel_hour_minutes(series: pd.Series) -> pd.Series:
    return np.floor(pd.to_numeric(series, errors="coerce").astype("float64") / 60.0).astype("Int64")


def clean_feature_frame(df: pd.DataFrame, feature: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["stay_id", "hour", feature])
    df[feature] = pd.to_numeric(df[feature], errors="coerce")
    low, high = RANGE_LIMITS.get(feature, (-np.inf, np.inf))
    df = df[(df[feature] >= low) & (df[feature] <= high)].copy()
    if df.empty:
        return pd.DataFrame(columns=["stay_id", "hour", feature])
    return df.groupby(["stay_id", "hour"], as_index=False)[feature].agg(AGG.get(feature, "mean"))


def add_feature(grid: pd.DataFrame, df: pd.DataFrame, feature: str) -> pd.DataFrame:
    if df.empty:
        return grid
    if feature in grid.columns:
        old = grid[["stay_id", "hour", feature]].rename(columns={feature: f"{feature}_old"})
        merged = old.merge(df, on=["stay_id", "hour"], how="outer")
        if AGG.get(feature) == "sum":
            merged[feature] = merged[[f"{feature}_old", feature]].sum(axis=1, min_count=1)
        elif AGG.get(feature) == "min":
            merged[feature] = merged[[f"{feature}_old", feature]].min(axis=1, skipna=True)
        else:
            merged[feature] = merged[[f"{feature}_old", feature]].max(axis=1, skipna=True)
        grid = grid.drop(columns=[feature]).merge(merged[["stay_id", "hour", feature]], on=["stay_id", "hour"], how="left")
    else:
        grid = grid.merge(df, on=["stay_id", "hour"], how="left")
    return grid


def duck_query(con: duckdb.DuckDBPyConnection, query: str) -> pd.DataFrame:
    return con.execute(query).df()


def build_vitals(con: duckdb.DuckDBPyConnection, db_root: Path) -> dict[str, pd.DataFrame]:
    vp = csv_path(db_root, "vitalPeriodic")
    va = csv_path(db_root, "vitalAperiodic")
    periodic = duck_query(con, f"""
        SELECT patientunitstayid AS stay_id,
               CAST(floor(observationoffset / 60.0) AS INTEGER) AS hour,
               max(heartrate) AS hr,
               min(systemicsystolic) AS sbp,
               min(systemicdiastolic) AS dbp,
               min(systemicmean) AS map,
               max(respiration) AS rr,
               min(sao2) AS spo2,
               max(temperature) AS temp
        FROM read_csv_auto('{vp}', strict_mode=false)
        JOIN cohort_ids ON patientunitstayid = stay_id
        WHERE observationoffset >= 0 AND observationoffset < {HOURS * 60}
        GROUP BY 1, 2
    """)
    aperiodic = duck_query(con, f"""
        SELECT patientunitstayid AS stay_id,
               CAST(floor(observationoffset / 60.0) AS INTEGER) AS hour,
               min(noninvasivesystolic) AS sbp,
               min(noninvasivediastolic) AS dbp,
               min(noninvasivemean) AS map
        FROM read_csv_auto('{va}', strict_mode=false)
        JOIN cohort_ids ON patientunitstayid = stay_id
        WHERE observationoffset >= 0 AND observationoffset < {HOURS * 60}
        GROUP BY 1, 2
    """)
    out = {}
    for feature in ["hr", "sbp", "dbp", "map", "rr", "spo2", "temp"]:
        frames = []
        if feature in periodic:
            frames.append(periodic[["stay_id", "hour", feature]].dropna())
        if feature in aperiodic:
            frames.append(aperiodic[["stay_id", "hour", feature]].dropna())
        out[feature] = clean_feature_frame(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), feature)
    return out


def build_labs(con: duckdb.DuckDBPyConnection, db_root: Path) -> dict[str, pd.DataFrame]:
    lab = csv_path(db_root, "lab")
    lab_names = "', '".join(name.replace("'", "''") for name in LAB_MAP)
    rows = duck_query(con, f"""
        SELECT patientunitstayid AS stay_id,
               CAST(floor(labresultoffset / 60.0) AS INTEGER) AS hour,
               labname,
               labresult
        FROM read_csv_auto('{lab}', strict_mode=false)
        JOIN cohort_ids ON patientunitstayid = stay_id
        WHERE labresultoffset >= 0 AND labresultoffset < {HOURS * 60}
          AND labname IN ('{lab_names}')
    """)
    if rows.empty:
        return {}
    rows["feature"] = rows["labname"].map(LAB_MAP)
    rows["value"] = pd.to_numeric(rows["labresult"], errors="coerce")
    rows.loc[rows["feature"] == "fio2", "value"] = np.where(rows.loc[rows["feature"] == "fio2", "value"] <= 1.0, rows.loc[rows["feature"] == "fio2", "value"] * 100.0, rows.loc[rows["feature"] == "fio2", "value"])
    rows = rows.dropna(subset=["feature", "value"])
    return {
        feature: clean_feature_frame(sub[["stay_id", "hour", "value"]].rename(columns={"value": feature}), feature)
        for feature, sub in rows.groupby("feature", sort=False)
    }


def parse_numeric_text(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace("%", "", regex=False)
    text = text.str.extract(r"([-+]?\d*\.?\d+)", expand=False)
    return pd.to_numeric(text, errors="coerce")


def build_respiration(con: duckdb.DuckDBPyConnection, db_root: Path) -> dict[str, pd.DataFrame]:
    rc = csv_path(db_root, "respiratoryCharting")
    rows = duck_query(con, f"""
        SELECT patientunitstayid AS stay_id,
               CAST(floor(respchartoffset / 60.0) AS INTEGER) AS hour,
               respchartvaluelabel,
               respchartvalue
        FROM read_csv_auto('{rc}', strict_mode=false)
        JOIN cohort_ids ON patientunitstayid = stay_id
        WHERE respchartoffset >= 0 AND respchartoffset < {HOURS * 60}
          AND (
              lower(respchartvaluelabel) LIKE '%fio2%'
              OR lower(respchartvaluelabel) LIKE '%f io2%'
              OR lower(respchartvaluelabel) LIKE '%o2 percentage%'
              OR lower(respchartvaluelabel) LIKE '%lpm o2%'
              OR lower(respchartvaluelabel) LIKE '%oxygen flow%'
              OR lower(respchartvaluelabel) LIKE '%vent on/off%'
              OR lower(respchartvaluelabel) LIKE '%ventilator%'
              OR lower(respchartvaluelabel) LIKE '%mechanical ventilation%'
              OR lower(respchartvaluelabel) LIKE '%peep%'
              OR lower(respchartvaluelabel) LIKE '%cpap%'
              OR lower(respchartvaluelabel) LIKE '%vent rate%'
              OR lower(respchartvaluelabel) LIKE '%tidal volume%'
              OR lower(respchartvaluelabel) LIKE '%minute vent%'
              OR lower(respchartvaluelabel) LIKE '%mean airway pressure%'
              OR lower(respchartvaluelabel) LIKE '%adult con setting%'
              OR lower(respchartvaluelabel) LIKE '%adult con pt/vent%'
              OR lower(respchartvaluelabel) LIKE '%niv setting%'
              OR lower(respchartvaluelabel) LIKE '%non-invasive ventilation mode%'
              OR lower(respchartvaluelabel) LIKE '%secured at-ett%'
          )
    """)
    out: dict[str, pd.DataFrame] = {}
    if rows.empty:
        return out
    label = rows["respchartvaluelabel"].astype(str).str.lower()
    fio2_rows = rows[label.str.contains("fio2|o2 percentage", regex=True, na=False)].copy()
    fio2_rows["fio2"] = parse_numeric_text(fio2_rows["respchartvalue"])
    fio2_rows.loc[fio2_rows["fio2"] <= 1.0, "fio2"] *= 100.0
    out["fio2"] = clean_feature_frame(fio2_rows[["stay_id", "hour", "fio2"]], "fio2")

    flow_rows = rows[label.str.contains("lpm o2|oxygen flow", regex=True, na=False)].copy()
    flow = parse_numeric_text(flow_rows["respchartvalue"])
    flow_rows["fio2"] = np.select(
        [flow >= 10, flow >= 8, flow >= 6, flow >= 5, flow >= 4, flow >= 3, flow >= 2, flow >= 1],
        [90, 80, 60, 45, 36, 32, 28, 24],
        default=np.nan,
    )
    out["fio2"] = clean_feature_frame(pd.concat([out.get("fio2", pd.DataFrame()), flow_rows[["stay_id", "hour", "fio2"]]], ignore_index=True), "fio2")

    vent_rows = rows[label.str.contains(
        "vent|ventilator|mechanical ventilation|peep|cpap|vent rate|tidal volume|minute vent|mean airway pressure|adult con setting|adult con pt/vent|niv setting|non-invasive ventilation mode|secured at-ett",
        regex=True,
        na=False,
    )].copy()
    value = vent_rows["respchartvalue"].astype(str).str.lower()
    active = value.str.contains("on|yes|continued|active|assist|control|simv|cpap|bipap|pressure|volume", regex=True, na=False)
    inactive = value.str.contains("off|discontinued|extubat|room air|none", regex=True, na=False)
    setting_evidence = vent_rows["respchartvaluelabel"].astype(str).str.contains(
        "PEEP|CPAP|Vent Rate|Tidal Volume|Minute Vent|Mean Airway Pressure|Mechanical Ventilator|Adult Con Setting|Adult Con Pt/Vent|NIV Setting|Non-invasive Ventilation Mode|Secured at-ETT",
        case=False,
        regex=True,
        na=False,
    )
    vent_rows["orig_vent"] = np.where((active | setting_evidence) & ~inactive, 1.0, np.nan)
    out["orig_vent"] = clean_feature_frame(vent_rows[["stay_id", "hour", "orig_vent"]], "orig_vent")
    return out


def build_respiratory_care_vent(con: duckdb.DuckDBPyConnection, db_root: Path) -> pd.DataFrame:
    path = csv_path(db_root, "respiratoryCare")
    rows = duck_query(con, f"""
        SELECT patientunitstayid AS stay_id,
               respcarestatusoffset,
               airwaytype,
               ventstartoffset,
               ventendoffset
        FROM read_csv_auto('{path}', strict_mode=false)
        JOIN cohort_ids ON patientunitstayid = stay_id
        WHERE respcarestatusoffset >= 0 AND respcarestatusoffset < {HOURS * 60}
          AND (
              (ventstartoffset IS NOT NULL AND ventstartoffset < {HOURS * 60})
              OR lower(airwaytype) IN ('oral ett', 'nasal ett', 'tracheostomy', 'cricothyrotomy', 'double-lumen tube')
          )
    """)
    if rows.empty:
        return pd.DataFrame(columns=["stay_id", "hour", "orig_vent"])
    records = []
    for row in rows.itertuples(index=False):
        airway = str(row.airwaytype).lower()
        if airway in {"oral ett", "nasal ett", "tracheostomy", "cricothyrotomy", "double-lumen tube"} and not pd.isna(row.respcarestatusoffset):
            hour = int(np.floor(float(row.respcarestatusoffset) / 60.0))
            if 0 <= hour < HOURS:
                records.append((int(row.stay_id), hour, 1.0))
        if pd.isna(row.ventstartoffset):
            continue
        vstart = float(row.ventstartoffset)
        vend = None if pd.isna(row.ventendoffset) else float(row.ventendoffset)
        # Reject eICU placeholder 0/0 intervals and pre-ICU starts without positive ICU end
        if vstart == 0.0 and (vend is None or vend == 0.0):
            continue
        if vstart < 0.0 and (vend is None or vend <= 0.0):
            continue
        start = max(0, int(np.floor(vstart / 60.0)))
        if vend is None or vend <= vstart:
            end = start
        else:
            end = min(HOURS - 1, int(np.floor((vend - 1.0) / 60.0)))
        if start < HOURS and end >= start:
            for hour in range(start, min(end, HOURS - 1) + 1):
                records.append((int(row.stay_id), hour, 1.0))
    return clean_feature_frame(pd.DataFrame(records, columns=["stay_id", "hour", "orig_vent"]), "orig_vent")


def build_nurse_charting(con: duckdb.DuckDBPyConnection, db_root: Path) -> dict[str, pd.DataFrame]:
    path = csv_path(db_root, "nurseCharting")
    rows = duck_query(con, f"""
        SELECT patientunitstayid AS stay_id,
               CAST(floor(nursingchartoffset / 60.0) AS INTEGER) AS hour,
               nursingchartcelltypevallabel,
               nursingchartcelltypevalname,
               nursingchartvalue
        FROM read_csv_auto('{path}', strict_mode=false)
        JOIN cohort_ids ON patientunitstayid = stay_id
        WHERE nursingchartoffset >= 0 AND nursingchartoffset < {HOURS * 60}
          AND (
              lower(nursingchartcelltypevallabel) LIKE '%glasgow coma score%'
              OR lower(nursingchartcelltypevallabel) LIKE '%score (glasgow coma scale)%'
              OR lower(nursingchartcelltypevallabel) = 'temperature'
          )
    """)
    out: dict[str, pd.DataFrame] = {}
    if rows.empty:
        return {"gcs": pd.DataFrame(columns=["stay_id", "hour", "gcs"]), "temp": pd.DataFrame(columns=["stay_id", "hour", "temp"])}
    lbl = rows["nursingchartcelltypevallabel"].astype(str).str.lower()
    valname = rows["nursingchartcelltypevalname"].astype(str)

    gcs_rows = rows[lbl.str.contains("glasgow coma", regex=False, na=False)].copy()
    if not gcs_rows.empty:
        gcs_rows["score"] = parse_numeric_text(gcs_rows["nursingchartvalue"])
        total = gcs_rows[
            valname.loc[gcs_rows.index].str.contains("GCS Total|Value", case=False, na=False)
            & gcs_rows["score"].between(3, 15)
        ].copy()
        out["gcs"] = clean_feature_frame(total[["stay_id", "hour", "score"]].rename(columns={"score": "gcs"}), "gcs")
    else:
        out["gcs"] = pd.DataFrame(columns=["stay_id", "hour", "gcs"])

    temp_rows = rows[lbl == "temperature"].copy()
    if not temp_rows.empty:
        tval = parse_numeric_text(temp_rows["nursingchartvalue"])
        tname = valname.loc[temp_rows.index].str.lower()
        is_c = tname.str.contains("(c)", regex=False, na=False)
        is_f = tname.str.contains("(f)", regex=False, na=False)
        temp_c = np.where(is_f | (~is_c & (tval > 50.0)), (tval - 32.0) / 1.8, tval)
        temp_rows["temp"] = np.where(is_c | is_f, temp_c, np.nan)
        out["temp"] = clean_feature_frame(temp_rows[["stay_id", "hour", "temp"]].dropna(), "temp")
    else:
        out["temp"] = pd.DataFrame(columns=["stay_id", "hour", "temp"])
    return out


def build_gcs(con: duckdb.DuckDBPyConnection, db_root: Path) -> pd.DataFrame:
    return build_nurse_charting(con, db_root)["gcs"]


def build_vasopressors(con: duckdb.DuckDBPyConnection, db_root: Path) -> dict[str, pd.DataFrame]:
    path = csv_path(db_root, "infusionDrug")
    rows = duck_query(con, f"""
        SELECT patientunitstayid AS stay_id,
               CAST(floor(infusionoffset / 60.0) AS INTEGER) AS hour,
               drugname,
               drugrate
        FROM read_csv_auto('{path}', strict_mode=false)
        JOIN cohort_ids ON patientunitstayid = stay_id
        WHERE infusionoffset >= 0 AND infusionoffset < {HOURS * 60}
          AND (
              lower(drugname) LIKE '%dobutamine%'
              OR lower(drugname) LIKE '%dopamine%'
              OR lower(drugname) LIKE '%epinephrine%'
              OR lower(drugname) LIKE '%epinepherine%'
              OR lower(drugname) LIKE '%norepinephrine%'
              OR lower(drugname) LIKE '%levophed%'
          )
    """)
    out = {}
    if rows.empty:
        return out
    rate = parse_numeric_text(rows["drugrate"])
    rows = rows[rate.notna() & (rate > 0)].copy()
    if rows.empty:
        return out
    name = rows["drugname"].astype(str).str.lower()
    is_norepi = name.str.contains("norepinephrine|levophed", regex=True, na=False)
    for feature, match_mask in [
        ("orig_dobutamine", name.str.contains("dobutamine", regex=False, na=False)),
        ("orig_dopamine", name.str.contains("dopamine", regex=False, na=False)),
        ("orig_epinephrine", name.str.contains("epinephrine|epinepherine", regex=True, na=False) & ~is_norepi),
        ("orig_norepinephrine", is_norepi),
    ]:
        sub = rows[match_mask].copy()
        sub[feature] = 1.0
        out[feature] = clean_feature_frame(sub[["stay_id", "hour", feature]], feature)
    return out


def build_urine(con: duckdb.DuckDBPyConnection, db_root: Path) -> pd.DataFrame:
    path = csv_path(db_root, "intakeOutput")
    rows = duck_query(con, f"""
        SELECT patientunitstayid AS stay_id,
               CAST(floor(intakeoutputoffset / 60.0) AS INTEGER) AS hour,
               outputtotal,
               cellvaluenumeric,
               celllabel,
               cellpath
        FROM read_csv_auto('{path}', strict_mode=false)
        JOIN cohort_ids ON patientunitstayid = stay_id
        WHERE intakeoutputoffset >= 0 AND intakeoutputoffset < {HOURS * 60}
          AND (
              lower(celllabel) LIKE '%urine%'
              OR lower(cellpath) LIKE '%urine%'
              OR lower(celllabel) LIKE '%foley%'
              OR lower(cellpath) LIKE '%foley%'
          )
          AND NOT (
              lower(coalesce(celllabel, '')) LIKE '%count%'
              OR lower(coalesce(celllabel, '')) LIKE '%occurrence%'
              OR lower(coalesce(cellpath, '')) LIKE '%count%'
              OR lower(coalesce(cellpath, '')) LIKE '%occurrence%'
          )
    """)
    if rows.empty:
        return pd.DataFrame(columns=["stay_id", "hour", "orig_urineoutput"])
    rows["orig_urineoutput"] = pd.to_numeric(rows["cellvaluenumeric"], errors="coerce")
    rows["orig_urineoutput"] = rows["orig_urineoutput"].fillna(pd.to_numeric(rows["outputtotal"], errors="coerce"))
    rows = rows[(rows["orig_urineoutput"] >= 0) & (rows["orig_urineoutput"] <= 5000)].copy()
    hourly = clean_feature_frame(rows[["stay_id", "hour", "orig_urineoutput"]], "orig_urineoutput")
    return hourly[(hourly["orig_urineoutput"] >= 0) & (hourly["orig_urineoutput"] <= 5000)].copy()


def build_hourly_dataset(db_root: Path, out_dir: Path, chunk_size: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = read_patient_cohort(db_root, out_dir)
    matches = infection_evidence(db_root, base, out_dir, chunk_size)
    infection_ids = set(matches["patientunitstayid"].astype(int))
    cohort = base[base["patientunitstayid"].astype(int).isin(infection_ids)].copy()
    cohort.to_csv(out_dir / "eicu_infection_candidate_cohort.csv", index=False)

    con = duckdb.connect()
    con.register("cohort_ids", cohort[["patientunitstayid"]].rename(columns={"patientunitstayid": "stay_id"}))
    grid = pd.MultiIndex.from_product(
        [cohort["patientunitstayid"].astype(int).tolist(), list(range(HOURS))],
        names=["stay_id", "hour"],
    ).to_frame(index=False)
    for col in ORIG38 + ["fio2"]:
        grid[col] = np.nan

    def merge_feature_frames(target: dict[str, pd.DataFrame], incoming: dict[str, pd.DataFrame]) -> None:
        for feature, df in incoming.items():
            if feature in target and not target[feature].empty:
                target[feature] = clean_feature_frame(
                    pd.concat([target[feature], df], ignore_index=True), feature
                )
            else:
                target[feature] = df

    feature_frames: dict[str, pd.DataFrame] = {}
    merge_feature_frames(feature_frames, build_vitals(con, db_root))
    merge_feature_frames(feature_frames, build_labs(con, db_root))
    merge_feature_frames(feature_frames, build_respiration(con, db_root))
    merge_feature_frames(feature_frames, {"orig_vent": build_respiratory_care_vent(con, db_root)})
    merge_feature_frames(feature_frames, build_nurse_charting(con, db_root))
    merge_feature_frames(feature_frames, build_vasopressors(con, db_root))
    merge_feature_frames(feature_frames, {"orig_urineoutput": build_urine(con, db_root)})

    for feature, df in feature_frames.items():
        grid = add_feature(grid, df, feature)

    grid = add_oxygenation_features(grid, out_dir)
    features = grid.rename(columns={"orig_urineoutput": "urine_output", "orig_vent": "mech_vent"}).copy()
    features["orig_urineoutput"] = features["urine_output"]
    features["orig_vent"] = features["mech_vent"]
    for col in ORIG38 + ["urine_output", "mech_vent", "fio2"]:
        if col not in features.columns:
            features[col] = np.nan
    return base, cohort, features[["stay_id", "hour"] + ORIG38 + ["urine_output", "mech_vent", "fio2"]]


def add_oxygenation_features(grid: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    df = grid.sort_values(["stay_id", "hour"]).copy()
    stay = df["stay_id"]
    hour = pd.to_numeric(df["hour"], errors="coerce")
    fio2 = pd.to_numeric(df["fio2"], errors="coerce")
    po2 = pd.to_numeric(df["po2"], errors="coerce")
    spo2 = pd.to_numeric(df["spo2"], errors="coerce")

    fio2_hour = hour.where(fio2.notna())
    prev_hour = fio2_hour.groupby(stay, sort=False).ffill()
    next_hour = fio2_hour.groupby(stay, sort=False).bfill()
    prev_fio2 = fio2.groupby(stay, sort=False).ffill()
    next_fio2 = fio2.groupby(stay, sort=False).bfill()
    prev_gap = hour - prev_hour
    next_gap = next_hour - hour

    prev_ok = prev_fio2.notna() & (prev_gap <= FIO2_BACKWARD_HOURS)
    next_ok = next_fio2.notna() & (next_gap <= FIO2_FORWARD_HOURS)
    use_next = next_ok & (~prev_ok | (next_gap < prev_gap))
    matched_fio2 = prev_fio2.where(prev_ok)
    matched_fio2 = matched_fio2.where(~use_next, next_fio2)

    same_hour = po2.notna() & fio2.notna()
    pf_nearest = po2.notna() & matched_fio2.notna() & ~same_hour
    pf_value = po2 / (matched_fio2 / 100.0)
    sf_ratio = spo2 / (matched_fio2 / 100.0)
    sf_equiv_pf = ((sf_ratio - SF_TO_PF_INTERCEPT) / SF_TO_PF_SLOPE).clip(lower=0.0, upper=500.0)
    sf_fallback = ~same_hour & ~pf_nearest & spo2.between(50, 100) & matched_fio2.notna()

    oxygenation = pd.Series(np.nan, index=df.index, dtype="float64")
    source = pd.Series("missing_default", index=df.index, dtype="object")
    oxygenation.loc[same_hour] = (po2 / (fio2 / 100.0)).loc[same_hour]
    source.loc[same_hour] = "PF_same_hour"
    oxygenation.loc[pf_nearest] = pf_value.loc[pf_nearest]
    source.loc[pf_nearest] = "PF_nearest"
    oxygenation.loc[sf_fallback] = sf_equiv_pf.loc[sf_fallback]
    source.loc[sf_fallback] = "SF_fallback"

    df["pao2fio2"] = oxygenation.clip(lower=0.0, upper=1000.0)
    source_df = pd.DataFrame(
        {
            "stay_id": df["stay_id"].astype(int),
            "hour": df["hour"].astype(int),
            "oxygenation_source": source,
            "oxygenation_fio2": matched_fio2,
            "po2": po2,
            "spo2": spo2,
            "spo2fio2": sf_ratio,
            "pao2fio2": oxygenation,
            "prev_fio2_gap_hours": prev_gap,
            "next_fio2_gap_hours": next_gap,
        }
    )
    source_df.to_csv(out_dir / "eicu_oxygenation_source_hourly.csv", index=False)
    summary = []
    total_rows = len(source_df)
    for src, sub in source_df.groupby("oxygenation_source", sort=False):
        summary.append(
            {
                "oxygenation_source": src,
                "rows": int(len(sub)),
                "row_rate": float(len(sub) / total_rows),
                "stays": int(sub["stay_id"].nunique()),
            }
        )
    pd.DataFrame(summary).to_csv(out_dir / "eicu_oxygenation_source_summary.csv", index=False)
    return df.sort_index()


def calculate_sofa(features: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    df = features.sort_values(["stay_id", "hour"]).copy()
    sofa_cols = ["pao2fio2", "platelet", "bilirubin_total", "map", "gcs", "creatinine", "urine_output", "mech_vent", "orig_norepinephrine", "orig_epinephrine", "orig_dopamine", "orig_dobutamine"]
    for col in sofa_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[sofa_cols] = df.groupby("stay_id", sort=False)[sofa_cols].ffill()
    defaults = {
        "pao2fio2": 500.0, "platelet": 250.0, "bilirubin_total": 0.6, "map": 80.0,
        "gcs": 15.0, "creatinine": 0.8, "urine_output": 100.0, "mech_vent": 0.0,
        "orig_norepinephrine": 0.0, "orig_epinephrine": 0.0, "orig_dopamine": 0.0, "orig_dobutamine": 0.0,
    }
    for col, value in defaults.items():
        df[col] = df[col].fillna(value)
    pf = df["pao2fio2"]
    vent = df["mech_vent"].fillna(0)
    df["sofa_resp"] = np.select([(pf < 100) & (vent > 0), (pf < 200) & (vent > 0), pf < 300, pf < 400], [4, 3, 2, 1], default=0)
    platelet = df["platelet"]
    df["sofa_coag"] = np.select([platelet < 20, platelet < 50, platelet < 100, platelet < 150], [4, 3, 2, 1], default=0)
    bili = df["bilirubin_total"]
    df["sofa_liver"] = np.select([bili > 12, bili > 6, bili > 2, bili > 1.2], [4, 3, 2, 1], default=0)
    pressor_high = (df["orig_norepinephrine"] > 0) | (df["orig_epinephrine"] > 0)
    pressor_low = (df["orig_dopamine"] > 0) | (df["orig_dobutamine"] > 0)
    df["sofa_cv"] = np.select([pressor_high, pressor_low, df["map"] < 70], [3, 2, 1], default=0)
    gcs = df["gcs"]
    df["sofa_cns"] = np.select([gcs < 6, gcs < 10, gcs < 13, gcs < 15], [4, 3, 2, 1], default=0)
    creat = df["creatinine"]
    creat_score = np.select([creat > 5, creat > 3.5, creat > 2, creat > 1.2], [4, 3, 2, 1], default=0)
    urine_24h = df.groupby("stay_id", sort=False)["urine_output"].rolling(window=24, min_periods=24).sum().reset_index(level=0, drop=True)
    urine_score = np.select([urine_24h < 200, urine_24h < 500], [4, 3], default=0)
    urine_score = np.where(df["hour"] < 24, 0, urine_score)
    df["sofa_renal"] = np.maximum(creat_score, urine_score)
    df["sofa_total"] = df[["sofa_resp", "sofa_coag", "sofa_liver", "sofa_cv", "sofa_cns", "sofa_renal"]].sum(axis=1)
    out = df[["stay_id", "hour", "sofa_resp", "sofa_coag", "sofa_liver", "sofa_cv", "sofa_cns", "sofa_renal", "sofa_total"]]
    out.to_csv(out_dir / "eicu_hourly_sofa_approx_all_infection_candidates.csv", index=False)
    return out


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
