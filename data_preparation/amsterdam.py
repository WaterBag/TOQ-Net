from __future__ import annotations

import json
import re
from pathlib import Path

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
MS_PER_HOUR = 60 * 60 * 1000

FEATURE_MAP: dict[int, list[str]] = {
    6640: ["hr"], 13075: ["hr"],
    6641: ["sbp"], 6678: ["sbp"], 8841: ["sbp"],
    6643: ["dbp"], 6680: ["dbp"], 8842: ["dbp"],
    6642: ["map"], 6679: ["map"], 8843: ["map"], 13093: ["map"], 14454: ["map"], 16612: ["map"],
    8873: ["rr"], 12266: ["rr"], 8874: ["rr"], 13092: ["rr"], 14455: ["rr"], 16613: ["rr"],
    6709: ["spo2"],
    8658: ["temp"], 8659: ["temp"], 8662: ["temp"], 13058: ["temp"], 13059: ["temp"],
    13060: ["temp"], 13061: ["temp"], 13062: ["temp"], 13063: ["temp"], 13952: ["temp"], 16110: ["temp"],
    6848: ["ph"], 12310: ["ph"], 13080: ["ph"], 14467: ["ph"], 16625: ["ph"],
    7433: ["po2"], 9996: ["po2"], 21214: ["po2"],
    6846: ["pco2"], 9990: ["pco2"], 21213: ["pco2"],
    10053: ["lactate"],
    6779: ["wbc"], 9965: ["wbc"], 13073: ["wbc"], 14475: ["wbc"], 16633: ["wbc"],
    6778: ["hemoglobin"], 9960: ["hemoglobin"], 10286: ["hemoglobin"],
    6777: ["hematocrit"], 11423: ["hematocrit"], 11545: ["hematocrit"], 13074: ["hematocrit"], 14473: ["hematocrit"], 16631: ["hematocrit"],
    6797: ["platelet"], 9964: ["platelet"], 10409: ["platelet"], 14252: ["platelet"],
    6850: ["bun"], 9943: ["bun"],
    6836: ["creatinine"], 9941: ["creatinine"], 13069: ["creatinine"], 14479: ["creatinine"], 16637: ["creatinine"],
    6840: ["sodium"], 9924: ["sodium"], 13068: ["sodium"], 14480: ["sodium"], 16638: ["sodium"],
    6835: ["potassium"], 9927: ["potassium"], 13070: ["potassium"], 14478: ["potassium"], 16636: ["potassium"],
    6819: ["chloride"], 9930: ["chloride"],
    6817: ["calcium"], 9933: ["calcium"],
    9559: ["aniongap"],
    6810: ["bicarbonate"], 9992: ["bicarbonate"],
    6833: ["glucose"], 9947: ["glucose"], 9557: ["glucose"],
    6789: ["inr"], 11893: ["inr"], 11894: ["inr"],
    11944: ["ptt"], 17982: ["ptt"],
    6800: ["alt"], 11978: ["alt"],
    6806: ["ast"], 11990: ["ast"],
    9945: ["bilirubin_total"], 6813: ["bilirubin_total"],
    8794: ["orig_urineoutput"], 8796: ["orig_urineoutput"], 8798: ["orig_urineoutput"],
    8800: ["orig_urineoutput"], 8803: ["orig_urineoutput"], 10743: ["orig_urineoutput"], 10745: ["orig_urineoutput"],
    19921: ["orig_urineoutput"], 19922: ["orig_urineoutput"],
    6699: ["fio2"], 16246: ["fio2"],
}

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
    "orig_urineoutput": (0, np.inf),
}

GCS_COMPONENT_ITEMS = {
    6732: ("eye", lambda valueid: 5 - valueid),
    13077: ("eye", lambda valueid: valueid),
    14470: ("eye", lambda valueid: valueid - 4),
    16628: ("eye", lambda valueid: valueid - 4),
    19635: ("eye", lambda valueid: valueid - 4),
    19638: ("eye", lambda valueid: valueid - 8),
    6734: ("motor", lambda valueid: 7 - valueid),
    13072: ("motor", lambda valueid: valueid),
    14476: ("motor", lambda valueid: valueid - 6),
    16634: ("motor", lambda valueid: valueid - 6),
    19636: ("motor", lambda valueid: valueid - 6),
    19639: ("motor", lambda valueid: valueid - 12),
    6735: ("verbal", lambda valueid: max(1, 6 - valueid) if valueid != 8 else 1),
    13066: ("verbal", lambda valueid: max(1, valueid)),
    14482: ("verbal", lambda valueid: max(1, valueid - 5)),
    16640: ("verbal", lambda valueid: max(1, valueid - 5)),
    19637: ("verbal", lambda valueid: max(1, valueid - 9)),
    19640: ("verbal", lambda valueid: max(1, valueid - 15)),
}

DRUG_FEATURES = {
    7178: "orig_dobutamine",
    7179: "orig_dopamine",
    6818: "orig_epinephrine",
    7229: "orig_norepinephrine",
}

O2_FLOW_ITEMIDS = {8845, 10387, 18587}
FIO2_SUPPORT_ITEMIDS = {6699, 12279, 12282, 12329, 12369, 16246, 20134, 20656}
PO2_ITEMIDS = {7433, 9996, 21214}
O2_DEVICE_ITEMID = 8189
SPECIMEN_SOURCE_ITEMID = 11646

SEPSIS_RE = re.compile(
    r"sepsis|septic|infect|infectie|pneumoni|pneumonie|abscess|abces|peritonitis|cholangitis|meningitis|endocarditis",
    re.IGNORECASE,
)


def rel_hour_ms(series: pd.Series) -> pd.Series:
    return np.floor(series.astype("float64") / MS_PER_HOUR).astype("Int64")


def cohort_admittedat_map(cohort: pd.DataFrame) -> dict[int, float]:
    if "admittedat" not in cohort.columns:
        return {int(aid): 0.0 for aid in cohort["admissionid"].astype(int)}
    admitted = pd.to_numeric(cohort["admittedat"], errors="coerce").fillna(0.0).astype("float64")
    return dict(zip(cohort["admissionid"].astype(int), admitted))


def parse_midpoint(text: object) -> float:
    if pd.isna(text):
        return np.nan
    s = str(text)
    if s.endswith("+"):
        return float(s[:-1])
    if "-" in s:
        left, right = s.split("-", 1)
        return (float(left) + float(right)) / 2.0
    return np.nan


def convert_value(feature: str, itemid: int, unitid: int, value: pd.Series) -> pd.Series:
    out = pd.to_numeric(value, errors="coerce").astype("float64")
    if feature in {"po2", "pco2"} and int(itemid) in {21213, 21214}:
        out = out * 7.50061683
    if feature == "hemoglobin":
        out = out * 1.6114
    if feature == "hematocrit":
        out = np.where(out <= 1.0, out * 100.0, out)
    if feature == "bun":
        out = out * 2.801
    if feature == "creatinine":
        out = out / 88.4
    if feature == "calcium":
        out = out * 4.0
    if feature == "glucose":
        out = out * 18.0182
    if feature == "bilirubin_total":
        out = out / 17.104
    if feature == "fio2":
        out = np.where(out <= 1.0, out * 100.0, out)
    return pd.Series(out, index=value.index)


def combine_feature_frames(frames: list[pd.DataFrame], feature: str) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=["admissionid", "hour", feature])
    df = pd.concat(frames, ignore_index=True)
    low, high = RANGE_LIMITS.get(feature, (-np.inf, np.inf))
    df = df[(df[feature] >= low) & (df[feature] <= high)]
    agg = AGG.get(feature, "mean")
    grouped = df.groupby(["admissionid", "hour"], as_index=False)[feature].agg(agg)
    return grouped


def build_cohort(
    db_root: Path,
    out_dir: Path,
    chunk_size: int,
    cohort_mode: str = "sepsis_like_text",
    sepsis3_csv: Path | None = None,
) -> pd.DataFrame:
    admissions = pd.read_csv(db_root / "data" / "admissions.csv", encoding="latin1")
    admissions = admissions[admissions["location"].astype(str).str.contains("IC", na=False)].copy()
    admissions["age_mid"] = admissions["agegroup"].apply(parse_midpoint)
    admissions = admissions[admissions["age_mid"] >= 18]
    before_los = len(admissions)
    admissions = admissions[pd.to_numeric(admissions["lengthofstay"], errors="coerce") >= 48].copy()
    if cohort_mode == "sepsis3":
        if sepsis3_csv is None or not sepsis3_csv.exists():
            raise FileNotFoundError(f"--cohort-mode sepsis3 requires --sepsis3-csv, got {sepsis3_csv}")
        sepsis3 = pd.read_csv(sepsis3_csv)
        if "sepsis_episode" not in sepsis3.columns:
            raise KeyError(f"{sepsis3_csv} does not contain sepsis_episode")
        sepsis3_ids = set(sepsis3.loc[sepsis3["sepsis_episode"].astype(bool), "admissionid"].astype(int))
        cohort = admissions[admissions["admissionid"].astype(int).isin(sepsis3_ids)].copy()
        cohort = cohort.sort_values(["patientid", "admittedat", "admissionid"]).groupby("patientid", as_index=False).head(1)
        cohort = cohort.sort_values("admissionid")
        out_dir.mkdir(parents=True, exist_ok=True)
        cohort.to_csv(out_dir / "amsterdam_external_cohort.csv", index=False)
        pd.DataFrame({"admissionid": sorted(sepsis3_ids)}).to_csv(out_dir / "amsterdam_sepsis3_episode_admissionids.csv", index=False)
        summary = {
            "cohort_mode": "sepsis3",
            "candidate_before_los_filter": int(before_los),
            "candidate_after_ic_age_los_filter": int(len(admissions)),
            "sepsis3_episode_admissions_before_filters": int(len(sepsis3_ids)),
            "sepsis3_admissions_after_filters_first_patient": int(len(cohort)),
            "definition": "AmsterdamUMCdb Sepsis-3 episode admission with MIMIC-style ICU/adult/LOS/first-patient filters",
            "sepsis3_csv": str(sepsis3_csv),
        }
        (out_dir / "amsterdam_cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return cohort

    admissions = admissions.sort_values(["patientid", "admittedat", "admissionid"]).groupby("patientid", as_index=False).head(1)
    candidate_ids = set(admissions["admissionid"].astype(int))

    matches = []
    usecols = ["admissionid", "itemid", "item", "value"]
    for chunk in pd.read_csv(db_root / "data" / "listitems.csv", encoding="latin1", usecols=usecols, chunksize=chunk_size):
        chunk = chunk[chunk["admissionid"].isin(candidate_ids)]
        if chunk.empty:
            continue
        text = chunk["item"].astype(str) + " " + chunk["value"].astype(str)
        hit = chunk[text.str.contains(SEPSIS_RE, na=False)]
        if not hit.empty:
            matches.append(hit[["admissionid", "itemid", "item", "value"]].copy())

    if matches:
        match_df = pd.concat(matches, ignore_index=True).drop_duplicates()
        sepsis_ids = set(match_df["admissionid"].astype(int))
    else:
        match_df = pd.DataFrame(columns=["admissionid", "itemid", "item", "value"])
        sepsis_ids = set()

    cohort = admissions[admissions["admissionid"].isin(sepsis_ids)].copy()
    cohort = cohort.sort_values("admissionid")
    out_dir.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(out_dir / "amsterdam_external_cohort.csv", index=False)
    match_df.to_csv(out_dir / "amsterdam_sepsis_like_diagnosis_matches.csv", index=False)
    summary = {
        "cohort_mode": "sepsis_like_text",
        "candidate_after_ic_age_first_stay": int(len(admissions)),
        "candidate_before_los_filter": int(before_los),
        "sepsis_like_admissions": int(len(cohort)),
        "definition": "location contains IC, adult agegroup, lengthofstay >= 48 hours, first ICU admission per patient, admission diagnosis/list item text matches sepsis-like regex",
    }
    (out_dir / "amsterdam_cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return cohort


def load_specimen_sources(db_root: Path, cohort: pd.DataFrame, chunk_size: int) -> pd.DataFrame:
    admission_ids = set(cohort["admissionid"].astype(int))
    admitted_map = cohort_admittedat_map(cohort)
    source_path = db_root / "data" / "freetextitems.csv"
    if not source_path.exists():
        return pd.DataFrame(columns=["admissionid", "measuredat", "specimen_source"])
    source_parts = []
    for chunk in pd.read_csv(
        source_path,
        encoding="latin1",
        usecols=["admissionid", "itemid", "value", "measuredat"],
        chunksize=chunk_size,
    ):
        chunk = chunk[chunk["admissionid"].isin(admission_ids) & (chunk["itemid"] == SPECIMEN_SOURCE_ITEMID)].copy()
        if not chunk.empty:
            admittedat = chunk["admissionid"].astype(int).map(admitted_map).astype("float64")
            chunk["measuredat"] = pd.to_numeric(chunk["measuredat"], errors="coerce") - admittedat
            source_parts.append(chunk[["admissionid", "measuredat", "value"]])
    specimen = (
        pd.concat(source_parts, ignore_index=True)
        if source_parts
        else pd.DataFrame(columns=["admissionid", "measuredat", "value"])
    )
    return specimen.rename(columns={"value": "specimen_source"})


def filter_arterial_po2(df: pd.DataFrame, specimen: pd.DataFrame) -> pd.DataFrame:
    if df.empty or specimen.empty:
        return df
    merged = df.merge(specimen, on=["admissionid", "measuredat"], how="left")
    arterial = merged["specimen_source"].isna() | merged["specimen_source"].astype(str).str.contains("art", case=False, na=False)
    return merged.loc[arterial, df.columns].copy()


def build_numeric_features(
    db_root: Path,
    cohort: pd.DataFrame,
    chunk_size: int,
    specimen: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    admission_ids = set(cohort["admissionid"].astype(int))
    admitted_map = cohort_admittedat_map(cohort)
    selected_itemids = set(FEATURE_MAP)
    if specimen is None:
        specimen = load_specimen_sources(db_root, cohort, chunk_size)
    frames: dict[str, list[pd.DataFrame]] = {name: [] for name in set(sum(FEATURE_MAP.values(), []))}
    usecols = ["admissionid", "itemid", "value", "unitid", "measuredat"]
    for chunk in pd.read_csv(db_root / "data" / "numericitems.csv", encoding="latin1", usecols=usecols, chunksize=chunk_size):
        chunk = chunk[chunk["admissionid"].isin(admission_ids) & chunk["itemid"].isin(selected_itemids)].copy()
        if chunk.empty:
            continue
        admittedat = chunk["admissionid"].astype(int).map(admitted_map).astype("float64")
        chunk["measuredat"] = pd.to_numeric(chunk["measuredat"], errors="coerce") - admittedat
        chunk["hour"] = rel_hour_ms(chunk["measuredat"])
        chunk = chunk[(chunk["hour"] >= 0) & (chunk["hour"] < HOURS)].copy()
        if chunk.empty:
            continue
        for itemid, item_chunk in chunk.groupby("itemid"):
            if int(itemid) in PO2_ITEMIDS:
                item_chunk = filter_arterial_po2(item_chunk, specimen)
                if item_chunk.empty:
                    continue
            for feature in FEATURE_MAP[int(itemid)]:
                out = item_chunk[["admissionid", "hour"]].copy()
                out[feature] = convert_value(feature, int(itemid), int(item_chunk["unitid"].iloc[0]), item_chunk["value"])
                frames[feature].append(out)
    return {feature: combine_feature_frames(parts, feature) for feature, parts in frames.items()}


def build_gcs(db_root: Path, cohort: pd.DataFrame, chunk_size: int) -> pd.DataFrame:
    admission_ids = set(cohort["admissionid"].astype(int))
    admitted_map = cohort_admittedat_map(cohort)
    itemids = set(GCS_COMPONENT_ITEMS)
    parts = []
    usecols = ["admissionid", "itemid", "valueid", "measuredat"]
    for chunk in pd.read_csv(db_root / "data" / "listitems.csv", encoding="latin1", usecols=usecols, chunksize=chunk_size):
        chunk = chunk[chunk["admissionid"].isin(admission_ids) & chunk["itemid"].isin(itemids)].copy()
        if chunk.empty:
            continue
        admittedat = chunk["admissionid"].astype(int).map(admitted_map).astype("float64")
        chunk["hour"] = rel_hour_ms(pd.to_numeric(chunk["measuredat"], errors="coerce") - admittedat)
        chunk = chunk[(chunk["hour"] >= 0) & (chunk["hour"] < HOURS)].copy()
        if chunk.empty:
            continue
        for itemid, item_chunk in chunk.groupby("itemid"):
            comp, func = GCS_COMPONENT_ITEMS[int(itemid)]
            out = item_chunk[["admissionid", "hour"]].copy()
            out[comp] = item_chunk["valueid"].apply(func).astype(float)
            parts.append(out)
    if not parts:
        return pd.DataFrame(columns=["admissionid", "hour", "gcs"])
    df = pd.concat(parts, ignore_index=True)
    wide = df.groupby(["admissionid", "hour"], as_index=False).agg({"eye": "max", "motor": "max", "verbal": "max"})
    wide["gcs"] = wide[["eye", "motor", "verbal"]].sum(axis=1, min_count=3)
    return wide[["admissionid", "hour", "gcs"]].dropna()


def add_interval_feature(
    grid: pd.DataFrame,
    intervals: pd.DataFrame,
    feature: str,
    admitted_map: dict[int, float] | None = None,
) -> None:
    if intervals.empty:
        grid[feature] = grid.get(feature, np.nan)
        return
    values = grid.set_index(["admissionid", "hour"])[feature] if feature in grid.columns else pd.Series(dtype=float)
    update = {}
    for row in intervals.itertuples(index=False):
        aid = int(row.admissionid)
        offset = admitted_map.get(aid, 0.0) if admitted_map is not None else 0.0
        rel_start = float(row.start) - offset
        rel_stop = float(row.stop) - offset
        if not (np.isfinite(rel_start) and np.isfinite(rel_stop)):
            continue
        if rel_stop <= 0 or rel_start >= HOURS * MS_PER_HOUR:
            continue
        start_hour = max(0, int(np.floor(rel_start / MS_PER_HOUR)))
        stop_hour = min(HOURS - 1, int(np.floor(max(rel_stop - 1, rel_start) / MS_PER_HOUR)))
        for hour in range(start_hour, stop_hour + 1):
            update[(aid, hour)] = 1.0
    if update:
        update_series = pd.Series(update, dtype=float)
        values = update_series if values.empty else pd.concat([values, update_series]).groupby(level=[0, 1]).max()
        grid[feature] = grid.set_index(["admissionid", "hour"]).index.map(values).astype(float)


def estimate_fio2_fraction(table: pd.DataFrame) -> pd.DataFrame:
    df = table.copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["valueid"] = pd.to_numeric(df["valueid"], errors="coerce")
    df["ventilatory_support"] = df["itemid"].isin(FIO2_SUPPORT_ITEMIDS)
    df["fio2"] = 0.21

    support = df["ventilatory_support"] & df["value"].notna()
    support_value = df.loc[support, "value"].astype(float)
    df.loc[support, "fio2"] = np.where(support_value > 1.0, support_value / 100.0, support_value)

    no_support = ~df["ventilatory_support"]
    nasal = df["valueid"].isin([2, 7])
    mask_low = df["valueid"].isin([1, 3, 4, 8, 9, 18, 19])
    mask_high = df["valueid"].isin([10, 11, 13, 14, 15, 16, 17])
    room_air = df["valueid"].isin([12])
    flow = df["value"]

    ind = no_support & nasal
    df.loc[ind & (flow >= 1) & (flow < 2), "fio2"] = 0.22
    df.loc[ind & (flow >= 2) & (flow < 3), "fio2"] = 0.25
    df.loc[ind & (flow >= 3) & (flow < 4), "fio2"] = 0.27
    df.loc[ind & (flow >= 4) & (flow < 5), "fio2"] = 0.30
    df.loc[ind & (flow >= 5), "fio2"] = 0.35

    ind = no_support & mask_low
    df.loc[ind & (flow >= 1) & (flow < 2), "fio2"] = 0.22
    df.loc[ind & (flow >= 2) & (flow < 3), "fio2"] = 0.25
    df.loc[ind & (flow >= 3) & (flow < 4), "fio2"] = 0.27
    df.loc[ind & (flow >= 4) & (flow < 5), "fio2"] = 0.30
    df.loc[ind & (flow >= 5) & (flow < 6), "fio2"] = 0.35
    df.loc[ind & (flow >= 6) & (flow < 7), "fio2"] = 0.40
    df.loc[ind & (flow >= 7) & (flow < 8), "fio2"] = 0.45
    df.loc[ind & (flow >= 8), "fio2"] = 0.50

    ind = no_support & mask_high
    df.loc[ind & (flow >= 6) & (flow < 7), "fio2"] = 0.60
    df.loc[ind & (flow >= 7) & (flow < 8), "fio2"] = 0.70
    df.loc[ind & (flow >= 8) & (flow < 9), "fio2"] = 0.80
    df.loc[ind & (flow >= 9) & (flow < 10), "fio2"] = 0.85
    df.loc[ind & (flow >= 10), "fio2"] = 0.90
    df.loc[no_support & room_air, "fio2"] = 0.21

    df.loc[(df["fio2"] < 0.20) | (df["fio2"] > 1.0), "fio2"] = np.nan
    return df.dropna(subset=["fio2"])


def deduplicate_fio2_table(fio2_table: pd.DataFrame) -> pd.DataFrame:
    """Deterministically resolve identical-timestamp FiO2 records by clinical source priority:
    0: measured ventilator O2 concentration (12279), 1: set ventilator O2 concentration (12282),
    2: other ventilator support FiO2 items, 3: non-ventilatory oxygen-flow/device estimates.
    Remaining exact ties choose the highest (most conservative) FiO2."""
    if fio2_table.empty:
        return fio2_table[["admissionid", "fio2_measuredat", "fio2", "ventilatory_support"]]
    df = fio2_table.copy()
    itemids = pd.to_numeric(df["itemid"], errors="coerce").fillna(-1).astype(int)
    df["_priority"] = np.select(
        [itemids == 12279, itemids == 12282, df["ventilatory_support"].astype(bool)],
        [0, 1, 2],
        default=3,
    )
    df = df.sort_values(
        ["admissionid", "fio2_measuredat", "_priority", "fio2", "itemid"],
        ascending=[True, True, True, False, True],
        kind="mergesort",
    )
    df = df.drop_duplicates(subset=["admissionid", "fio2_measuredat"], keep="first")
    return df[["admissionid", "fio2_measuredat", "fio2", "ventilatory_support"]]


def nearest_fio2_for_pao2(pao2: pd.DataFrame, fio2: pd.DataFrame) -> pd.DataFrame:
    if pao2.empty or fio2.empty:
        return pd.DataFrame(columns=[*pao2.columns, "fio2_measuredat", "fio2", "ventilatory_support"])

    rows = []
    fio2_by_admission = {int(k): v.sort_values("fio2_measuredat") for k, v in fio2.groupby("admissionid", sort=False)}
    for admissionid, po2_group in pao2.groupby("admissionid", sort=False):
        f = fio2_by_admission.get(int(admissionid))
        if f is None or f.empty:
            continue
        p = po2_group.sort_values("measuredat").copy()
        f = f.drop(columns=["admissionid"], errors="ignore")
        f["ventilatory_support"] = f["ventilatory_support"].astype(object)
        prev_match = pd.merge_asof(
            p,
            f,
            left_on="measuredat",
            right_on="fio2_measuredat",
            direction="backward",
            tolerance=MS_PER_HOUR,
        )
        next_match = pd.merge_asof(
            p,
            f,
            left_on="measuredat",
            right_on="fio2_measuredat",
            direction="forward",
            tolerance=15 * 60 * 1000,
        )
        prev_diff = (prev_match["fio2_measuredat"] - prev_match["measuredat"]).abs()
        bin_end = (np.floor(next_match["measuredat"] / MS_PER_HOUR) + 1) * MS_PER_HOUR
        next_match.loc[next_match["fio2_measuredat"] >= bin_end, "fio2"] = np.nan
        next_diff = (next_match["fio2_measuredat"] - next_match["measuredat"]).abs()
        use_next = next_match["fio2"].notna() & (prev_match["fio2"].isna() | (next_diff < prev_diff))
        chosen = prev_match.copy()
        for col in ["fio2_measuredat", "fio2", "ventilatory_support"]:
            chosen.loc[use_next, col] = next_match.loc[use_next, col]
        rows.append(chosen[chosen["fio2"].notna()])

    if not rows:
        return pd.DataFrame(columns=[*pao2.columns, "fio2_measuredat", "fio2", "ventilatory_support"])
    return pd.concat(rows, ignore_index=True)


def build_official_respiration_features(db_root: Path, cohort: pd.DataFrame, chunk_size: int, out_dir: Path) -> pd.DataFrame:
    admission_ids = set(cohort["admissionid"].astype(int))
    admitted_map = cohort_admittedat_map(cohort)
    oxygen_itemids = O2_FLOW_ITEMIDS | FIO2_SUPPORT_ITEMIDS | PO2_ITEMIDS
    usecols = ["admissionid", "itemid", "value", "unitid", "measuredat"]
    parts = []
    for chunk in pd.read_csv(db_root / "data" / "numericitems.csv", encoding="latin1", usecols=usecols, chunksize=chunk_size):
        chunk = chunk[chunk["admissionid"].isin(admission_ids) & chunk["itemid"].isin(oxygen_itemids)].copy()
        if chunk.empty:
            continue
        admittedat = chunk["admissionid"].astype(int).map(admitted_map).astype("float64")
        chunk["measuredat"] = pd.to_numeric(chunk["measuredat"], errors="coerce") - admittedat
        chunk = chunk[(chunk["measuredat"] >= -(30 * 60 * 1000)) & (chunk["measuredat"] < HOURS * MS_PER_HOUR)]
        if not chunk.empty:
            parts.append(chunk)

    if not parts:
        return pd.DataFrame(columns=["admissionid", "hour", "pao2fio2_official", "fio2_official", "ventilatory_support_official"])

    numerics = pd.concat(parts, ignore_index=True)
    numerics["itemid"] = numerics["itemid"].astype(int)

    list_parts = []
    list_usecols = ["admissionid", "itemid", "valueid", "value", "measuredat"]
    for chunk in pd.read_csv(db_root / "data" / "listitems.csv", encoding="latin1", usecols=list_usecols, chunksize=chunk_size):
        chunk = chunk[chunk["admissionid"].isin(admission_ids) & (chunk["itemid"] == O2_DEVICE_ITEMID)].copy()
        if not chunk.empty:
            admittedat = chunk["admissionid"].astype(int).map(admitted_map).astype("float64")
            chunk["measuredat"] = pd.to_numeric(chunk["measuredat"], errors="coerce") - admittedat
            list_parts.append(chunk[["admissionid", "measuredat", "valueid", "value"]])
    o2_devices = pd.concat(list_parts, ignore_index=True) if list_parts else pd.DataFrame(columns=["admissionid", "measuredat", "valueid", "value"])
    o2_devices = o2_devices.rename(columns={"value": "O2_device"})

    source_path = db_root / "data" / "freetextitems.csv"
    if source_path.exists():
        source_parts = []
        text_usecols = ["admissionid", "itemid", "value", "measuredat"]
        for chunk in pd.read_csv(source_path, encoding="latin1", usecols=text_usecols, chunksize=chunk_size):
            chunk = chunk[chunk["admissionid"].isin(admission_ids) & (chunk["itemid"] == SPECIMEN_SOURCE_ITEMID)].copy()
            if not chunk.empty:
                admittedat = chunk["admissionid"].astype(int).map(admitted_map).astype("float64")
                chunk["measuredat"] = pd.to_numeric(chunk["measuredat"], errors="coerce") - admittedat
                source_parts.append(chunk[["admissionid", "measuredat", "value"]])
        specimen = pd.concat(source_parts, ignore_index=True) if source_parts else pd.DataFrame(columns=["admissionid", "measuredat", "value"])
    else:
        specimen = pd.DataFrame(columns=["admissionid", "measuredat", "value"])
    specimen = specimen.rename(columns={"value": "specimen_source"})

    fio2_table = numerics[numerics["itemid"].isin(O2_FLOW_ITEMIDS | FIO2_SUPPORT_ITEMIDS)].copy()
    fio2_table["value"] = pd.to_numeric(fio2_table["value"], errors="coerce")
    fio2_table = fio2_table[fio2_table["value"] > 0]
    fio2_table = fio2_table.merge(o2_devices, on=["admissionid", "measuredat"], how="left")
    fio2_table = estimate_fio2_fraction(fio2_table)
    fio2_table = fio2_table.rename(columns={"measuredat": "fio2_measuredat"})
    fio2_table = deduplicate_fio2_table(fio2_table)

    pao2 = numerics[numerics["itemid"].isin(PO2_ITEMIDS)].copy()
    pao2["pao2"] = pd.to_numeric(pao2["value"], errors="coerce")
    pao2.loc[pao2["unitid"].astype(int) == 152, "pao2"] *= 7.50061683
    pao2 = pao2.merge(specimen, on=["admissionid", "measuredat"], how="left")
    arterial = pao2["specimen_source"].isna() | pao2["specimen_source"].astype(str).str.contains("art", case=False, na=False)
    pao2 = pao2[arterial & (pao2["pao2"] >= 50)].copy()
    pao2 = pao2[["admissionid", "measuredat", "pao2", "specimen_source"]]

    oxygenation = nearest_fio2_for_pao2(pao2, fio2_table)
    if oxygenation.empty:
        return pd.DataFrame(columns=["admissionid", "hour", "pao2fio2_official", "fio2_official", "ventilatory_support_official"])

    oxygenation["pao2fio2_official"] = oxygenation["pao2"] / oxygenation["fio2"]
    oxygenation["fio2_official"] = oxygenation["fio2"] * 100.0
    oxygenation["ventilatory_support_official"] = oxygenation["ventilatory_support"].astype(float)
    oxygenation["hour"] = rel_hour_ms(oxygenation["measuredat"])
    oxygenation = oxygenation[(oxygenation["hour"] >= 0) & (oxygenation["hour"] < HOURS)].copy()
    hourly = oxygenation.groupby(["admissionid", "hour"], as_index=False).agg(
        pao2fio2_official=("pao2fio2_official", "min"),
        fio2_official=("fio2_official", "max"),
        ventilatory_support_official=("ventilatory_support_official", "max"),
    )
    oxygenation.to_csv(out_dir / "amsterdam_official_respiration_oxygenation_events.csv", index=False)
    hourly.to_csv(out_dir / "amsterdam_official_respiration_hourly.csv", index=False)
    return hourly


def build_hourly_dataset(
    db_root: Path,
    out_dir: Path,
    chunk_size: int,
    cohort_mode: str = "sepsis_like_text",
    sepsis3_csv: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohort = build_cohort(db_root, out_dir, chunk_size, cohort_mode, sepsis3_csv)
    if cohort.empty:
        raise ValueError("Amsterdam external cohort is empty.")
    grid = pd.MultiIndex.from_product(
        [cohort["admissionid"].astype(int).tolist(), list(range(HOURS))],
        names=["admissionid", "hour"],
    ).to_frame(index=False)
    for col in ORIG38 + ["fio2"]:
        grid[col] = np.nan

    numeric = build_numeric_features(db_root, cohort, chunk_size)
    numeric["gcs"] = build_gcs(db_root, cohort, chunk_size)
    for feature, df in numeric.items():
        if df.empty:
            continue
        grid = grid.drop(columns=[feature], errors="ignore").merge(df, on=["admissionid", "hour"], how="left")

    admitted_map = cohort_admittedat_map(cohort)
    process = pd.read_csv(db_root / "data" / "processitems.csv", encoding="latin1")
    process = process[process["admissionid"].isin(set(cohort["admissionid"].astype(int)))]
    vent = process[(process["itemid"] == 9328) | process["item"].astype(str).str.contains("Beadem", case=False, na=False)]
    add_interval_feature(grid, vent[["admissionid", "start", "stop"]], "orig_vent", admitted_map)

    drug_usecols = ["admissionid", "itemid", "start", "stop"]
    for chunk in pd.read_csv(db_root / "data" / "drugitems.csv", encoding="latin1", usecols=drug_usecols, chunksize=chunk_size):
        chunk = chunk[chunk["admissionid"].isin(set(cohort["admissionid"].astype(int))) & chunk["itemid"].isin(DRUG_FEATURES)]
        if chunk.empty:
            continue
        for itemid, sub in chunk.groupby("itemid"):
            add_interval_feature(grid, sub[["admissionid", "start", "stop"]], DRUG_FEATURES[int(itemid)], admitted_map)

    respiration = build_official_respiration_features(db_root, cohort, chunk_size, out_dir)
    if not respiration.empty:
        grid = grid.merge(respiration, on=["admissionid", "hour"], how="left")
        grid["pao2fio2"] = grid["pao2fio2_official"].combine_first(grid["pao2fio2"])
        grid["fio2"] = grid["fio2_official"].combine_first(grid["fio2"])
        official_vent = pd.to_numeric(grid["ventilatory_support_official"], errors="coerce")
        official_vent = official_vent.where(official_vent > 0)
        grid["orig_vent"] = pd.concat(
            [
                pd.to_numeric(grid.get("orig_vent"), errors="coerce"),
                official_vent,
            ],
            axis=1,
        ).max(axis=1, skipna=True)
        grid = grid.drop(columns=["pao2fio2_official", "fio2_official", "ventilatory_support_official"], errors="ignore")

    fallback_pf = grid["po2"].where(grid["po2"] >= 50) / (grid["fio2"] / 100.0)
    grid["pao2fio2"] = grid["pao2fio2"].fillna(fallback_pf).clip(lower=0.0, upper=1000.0)
    features = grid.rename(columns={"admissionid": "stay_id", "orig_urineoutput": "urine_output", "orig_vent": "mech_vent"}).copy()
    features["orig_urineoutput"] = features["urine_output"]
    features["orig_vent"] = features["mech_vent"]
    for col in ORIG38 + ["urine_output", "mech_vent", "fio2"]:
        if col not in features.columns:
            features[col] = np.nan
    features[["stay_id", "hour"] + ORIG38 + ["urine_output", "mech_vent", "fio2"]].to_csv(out_dir / "amsterdam_hourly_features_orig38.csv", index=False)
    return cohort, features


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
    out.to_csv(out_dir / "amsterdam_hourly_sofa_approx.csv", index=False)
    return out
