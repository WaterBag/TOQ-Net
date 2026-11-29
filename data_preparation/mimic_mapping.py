import os
from typing import Dict, Iterable, List
import numpy as np
import pandas as pd
MAPPED_DYNAMIC = {
    "hr": "hr",
    "sbp": "sbp",
    "dbp": "dbp",
    "map": "map",
    "rr": "rr",
    "spo2": "spo2",
    "temp": "temp",
    "gcs_total": "gcs",
    "ph": "ph",
    "po2": "po2",
    "pco2": "pco2",
    "pao2fio2": "pao2fio2",
    "lactate": "lactate",
    "wbc": "wbc",
    "hemoglobin": "hemoglobin",
    "hematocrit": "hematocrit",
    "platelet": "platelet",
    "bun": "bun",
    "creatinine": "creatinine",
    "sodium": "sodium",
    "potassium": "potassium",
    "chloride": "chloride",
    "aniongap": "aniongap",
    "bicarbonate": "bicarbonate",
    "glucose": "glucose",
    "pt": "pt",
    "ptt": "ptt",
    "inr": "inr",
    "alt": "alt",
    "ast": "ast",
    "bilirubin_total": "bilirubin_total",
    "rate_dobuta": "dobutamine",
    "rate_dopa": "dopamine",
    "rate_epi": "epinephrine",
    "rate_norepi": "norepinephrine",
    "urine_output": "urineoutput",
    "mech_vent": "vent",
}


def _resolve_dir(base_path: str, candidates: List[str]) -> str:
    for name in candidates:
        path = os.path.join(base_path, name)
        if os.path.isdir(path):
            return path
    return os.path.join(base_path, candidates[0])


def _resolve_csv(dir_path: str, stem: str) -> str:
    csv_path = os.path.join(dir_path, f"{stem}.csv")
    if os.path.isfile(csv_path):
        return csv_path
    gz_path = os.path.join(dir_path, f"{stem}.csv.gz")
    if os.path.isfile(gz_path):
        return gz_path
    return csv_path


def _build_itemid_to_features(feature_names: Iterable[str]) -> Dict[int, List[str]]:
    mapping: Dict[int, List[str]] = {}
    itemid_map = {
        "calcium": [50893],
    }
    for feature in feature_names:
        for itemid in itemid_map.get(feature, []):
            mapping.setdefault(int(itemid), []).append(feature)
    return mapping


def _attach_stay_id_for_labs(chunk: pd.DataFrame, icu_stays: pd.DataFrame, time_col: str) -> pd.DataFrame:
    if chunk.empty:
        return chunk
    chunk[time_col] = pd.to_datetime(chunk[time_col], errors="coerce")
    chunk = chunk.dropna(subset=[time_col])
    if chunk.empty:
        return chunk

    merged = chunk.merge(icu_stays, on=["subject_id", "hadm_id"], how="inner")
    if merged.empty:
        return merged

    merged = merged[(merged[time_col] >= merged["intime"]) & (merged[time_col] <= merged["outtime"])]
    return merged


def _extract_calcium(base_path: str, cohort_df: pd.DataFrame, chunksize: int) -> pd.DataFrame:
    hosp_dir = _resolve_dir(base_path, ["mimic_hosp", "hosp", "mimic_core"])
    icu_dir = _resolve_dir(base_path, ["mimic_icu", "icu"])
    labevents_path = _resolve_csv(hosp_dir, "labevents")
    icustays_path = _resolve_csv(icu_dir, "icustays")

    stay_id_set = set(cohort_df["stay_id"].astype("int64").tolist())
    icu_df = pd.read_csv(
        icustays_path,
        usecols=["stay_id", "subject_id", "hadm_id", "intime", "outtime"],
    )
    icu_df = icu_df[icu_df["stay_id"].isin(stay_id_set)].copy()
    icu_df["intime"] = pd.to_datetime(icu_df["intime"], errors="coerce")
    icu_df["outtime"] = pd.to_datetime(icu_df["outtime"], errors="coerce")
    icu_df = icu_df.dropna(subset=["intime", "outtime"])
    intime_map = icu_df.set_index("stay_id")["intime"]
    calcium_itemids = set(_build_itemid_to_features(["calcium"]).keys())

    calcium_frames: List[pd.DataFrame] = []
    if not os.path.isfile(labevents_path):
        raise FileNotFoundError(f"labevents not found: {labevents_path}")

    for chunk in pd.read_csv(
        labevents_path,
        usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"],
        chunksize=chunksize,
    ):
        chunk = chunk[chunk["itemid"].isin(calcium_itemids)]
        if chunk.empty:
            continue
        labs = _attach_stay_id_for_labs(chunk, icu_df, time_col="charttime")
        if labs.empty:
            continue
        labs["valuenum"] = pd.to_numeric(labs["valuenum"], errors="coerce")
        labs = labs.dropna(subset=["valuenum"])
        if labs.empty:
            continue
        labs["hour"] = ((labs["charttime"] - labs["intime"]).dt.total_seconds() // 3600).astype("Int64")
        labs = labs[(labs["hour"] >= 0) & (labs["hour"] <= 72)]
        if labs.empty:
            continue
        grouped = (
            labs.groupby(["stay_id", "hour"])["valuenum"]
            .mean()
            .reset_index(name="calcium")
        )
        calcium_frames.append(grouped)

    if not calcium_frames:
        return pd.DataFrame(columns=["stay_id", "hour", "calcium"])

    calcium_df = pd.concat(calcium_frames, ignore_index=True)
    calcium_df = (
        calcium_df.groupby(["stay_id", "hour"], as_index=False)["calcium"]
        .mean()
    )
    calcium_df["calcium"] = calcium_df["calcium"].where(
        (calcium_df["calcium"] >= 0) & (calcium_df["calcium"] <= 30)
    )
    return calcium_df.dropna(subset=["calcium"])
