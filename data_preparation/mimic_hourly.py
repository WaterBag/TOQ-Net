import argparse
import os
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

DEFAULT_BASE_PATH = "data/mimiciv"

ITEMID_MAP = {
    # --- Vitals (Aggregation: MEAN) ---
    "hr": [220045],
    "sbp": [220179, 220050],
    "dbp": [220180, 220051],
    "map": [220181, 220052, 225312],
    "rr": [220210, 224690],
    "spo2": [220277],
    "temp": [223761, 223762],

    # --- CNS (Aggregation: MIN - specific for GCS) ---
    "gcs_motor": [223901],
    "gcs_verbal": [223900],
    "gcs_eye": [220739],

    # --- Blood Gas (Aggregation: MEAN) ---
    "ph": [50820],
    "po2": [50821, 220224],
    "pco2": [50818, 220235],
    "pao2fio2": [],

    # --- Labs (Aggregation: MEAN) ---
    "lactate": [50813, 52442],
    "wbc": [51301, 51300],
    "platelet": [51265],
    "hemoglobin": [51222, 50811],
    "hematocrit": [51221, 50810],
    "creatinine": [50912],
    "bun": [51006],
    "bilirubin_total": [50885],
    "alt": [50861],
    "ast": [50878],
    "albumin": [50862],
    "pt": [51274],
    "ptt": [51275],
    "inr": [51237],
    "glucose": [50931, 50809, 220621, 226537],
    "aniongap": [50868],
    "sodium": [50983, 50824],
    "potassium": [50971, 50822],
    "chloride": [50902, 50806],
    "calcium": [50893],
    "bicarbonate": [50882],

    # --- Vasopressors (Aggregation: MAX RATE) ---
    "rate_norepi": [221906],
    "rate_epi": [221289],
    "rate_dopa": [221662],
    "rate_dobuta": [221653],
    "rate_phenyl": [221749],
    "rate_vaso": [222315],

    # --- Fluids (Aggregation: SUM) ---
    "urine_output": [226559, 226560, 226561, 226567],

    # --- Ventilation (Aggregation: MAX) ---
    "mech_vent": [223849, 223848, 220339],
    "fio2": [223835],
    "peep": [220339],
}

MIN_FEATURES = {
    "sbp",
    "dbp",
    "map",
    "spo2",
    "po2",
    "ph",
    "pao2fio2",
    "platelet",
    "hemoglobin",
    "hematocrit",
    "albumin",
    "bicarbonate",
    "gcs_motor",
    "gcs_verbal",
    "gcs_eye",
}

MAX_FEATURES = {
    "hr",
    "rr",
    "temp",
    "lactate",
    "creatinine",
    "bun",
    "bilirubin_total",
    "alt",
    "ast",
    "wbc",
    "pt",
    "ptt",
    "inr",
    "glucose",
    "aniongap",
    "rate_norepi",
    "rate_epi",
    "rate_dopa",
    "rate_dobuta",
    "rate_phenyl",
    "rate_vaso",
    "mech_vent",
    "fio2",
    "peep",
}

MEAN_FEATURES = {
    "sodium",
    "potassium",
    "chloride",
    "calcium",
    "pco2",
}
SUM_FEATURES = {"urine_output"}

AGG_BY_FEATURE = {
    **{k: "mean" for k in MEAN_FEATURES},
    **{k: "min" for k in MIN_FEATURES},
    **{k: "max" for k in MAX_FEATURES},
    **{k: "sum" for k in SUM_FEATURES},
}

DERIVED_FEATURES = {"gcs_total", "pao2fio2"}

RANGE_LIMITS = {
    # --- Vitals ---
    "hr": (0, 300),
    "sbp": (1, 400),
    "dbp": (1, 300),
    "map": (1, 300),
    "rr": (0, 100),
    "spo2": (0, 100),
    "temp": (20, 45),

    # --- Ventilation ---
    "fio2": (21, 100),
    "peep": (0, 40),

    # --- Blood Gas ---
    "po2": (0, 1000),
    "pco2": (0, 500),
    "ph": (6.5, 8.5),

    # --- Labs (Chemistry/Hematology) ---
    "sodium": (100, 180),
    "potassium": (0, 15),
    "chloride": (50, 150),
    "calcium": (0, 30),
    "bicarbonate": (0, 60),
    "glucose": (0, 2000),
    "creatinine": (0, 20),
    "bun": (0, 200),
    "lactate": (0, 30),
    "bilirubin_total": (0, 60),
    "albumin": (0, 10),
    "aniongap": (0, 100),

    # --- Liver Enzymes ---
    "alt": (0, 5000),
    "ast": (0, 5000),

    # --- Coagulation / Blood Counts ---
    "wbc": (0, 200),
    "platelet": (0, 2000),
    "hemoglobin": (0, 30),
    "hematocrit": (0, 100),
    "pt": (0, 200),
    "ptt": (0, 200),
    "inr": (0, 20),

    # --- Vasopressors (Rates) ---
    "rate_norepi": (0, 10),
    "rate_epi": (0, 10),
    "rate_dopa": (0, 50),
    "rate_dobuta": (0, 50),
    "rate_phenyl": (0, 300),
    "rate_vaso": (0, 1.0),
}

LAB_GENERAL_MAX = 100000
VASO_MAX_RATE = 1000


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
    for feature in feature_names:
        for itemid in ITEMID_MAP.get(feature, []):
            mapping.setdefault(int(itemid), []).append(feature)
    return mapping


def _update_mean(accum: Dict[str, pd.DataFrame], feature: str, grouped: pd.DataFrame) -> None:
    if feature not in accum:
        accum[feature] = grouped
        return
    accum[feature] = accum[feature].add(grouped, fill_value=0)


def _update_min(accum: Dict[str, pd.DataFrame], feature: str, grouped: pd.DataFrame) -> None:
    if feature not in accum:
        accum[feature] = grouped
        return
    combined = pd.concat([accum[feature], grouped])
    accum[feature] = combined.groupby(level=[0, 1]).min()


def _update_max(accum: Dict[str, pd.DataFrame], feature: str, grouped: pd.DataFrame) -> None:
    if feature not in accum:
        accum[feature] = grouped
        return
    combined = pd.concat([accum[feature], grouped])
    accum[feature] = combined.groupby(level=[0, 1]).max()


def _update_sum(accum: Dict[str, pd.DataFrame], feature: str, grouped: pd.DataFrame) -> None:
    if feature not in accum:
        accum[feature] = grouped
        return
    accum[feature] = accum[feature].add(grouped, fill_value=0)


def _apply_temp_conversion(values: pd.Series) -> pd.Series:
    values = values.copy()
    mask = values > 50
    values.loc[mask] = (values.loc[mask] - 32) / 1.8
    return values


def _clean_value(feature: str, values: pd.Series) -> pd.Series:
    values = values.copy()
    if feature in RANGE_LIMITS:
        lower, upper = RANGE_LIMITS[feature]
        values = values.where((values >= lower) & (values <= upper))
        return values

    if feature.startswith("rate_"):
        values = values.where((values >= 0) & (values <= VASO_MAX_RATE))
        return values

    if feature in {"wbc", "lactate", "hemoglobin", "hematocrit", "creatinine", "bun", "bilirubin_total", "alt", "ast", "albumin", "pt", "ptt", "inr", "glucose", "aniongap", "sodium", "potassium", "chloride", "bicarbonate", "ph"}:
        values = values.where((values >= 0) & (values <= LAB_GENERAL_MAX))
        return values

    if feature == "urine_output":
        values = values.where(values >= 0)
        return values

    return values


def _process_chunk(
    chunk: pd.DataFrame,
    time_col: str,
    value_col: str,
    intime_map: pd.Series,
    stay_id_set: set,
    itemid_to_features: Dict[int, List[str]],
    mean_accum: Dict[str, pd.DataFrame],
    min_accum: Dict[str, pd.DataFrame],
    max_accum: Dict[str, pd.DataFrame],
    sum_accum: Dict[str, pd.DataFrame],
) -> None:
    chunk = chunk[chunk["stay_id"].isin(stay_id_set)]
    if chunk.empty:
        return

    chunk = chunk[chunk["itemid"].isin(itemid_to_features.keys())]
    if chunk.empty:
        return

    chunk[value_col] = pd.to_numeric(chunk[value_col], errors="coerce")
    chunk = chunk.dropna(subset=[value_col])
    if chunk.empty:
        return

    chunk[time_col] = pd.to_datetime(chunk[time_col], errors="coerce")
    chunk = chunk.dropna(subset=[time_col])
    if chunk.empty:
        return

    chunk["feature"] = chunk["itemid"].map(itemid_to_features)
    chunk = chunk.explode("feature")
    chunk = chunk.dropna(subset=["feature"])

    if "temp" in chunk["feature"].values:
        temp_mask = chunk["feature"] == "temp"
        chunk.loc[temp_mask, value_col] = _apply_temp_conversion(chunk.loc[temp_mask, value_col])

    for feature in chunk["feature"].unique():
        feature_mask = chunk["feature"] == feature
        chunk.loc[feature_mask, value_col] = _clean_value(feature, chunk.loc[feature_mask, value_col])

    chunk = chunk.dropna(subset=[value_col])
    if chunk.empty:
        return

    if "mech_vent" in chunk["feature"].values:
        vent_mask = chunk["feature"] == "mech_vent"
        chunk.loc[vent_mask, value_col] = 1.0

    chunk["intime"] = chunk["stay_id"].map(intime_map)
    chunk = chunk.dropna(subset=["intime"])
    if chunk.empty:
        return

    rel_hours = (chunk[time_col] - chunk["intime"]).dt.total_seconds() // 3600
    chunk["hour"] = rel_hours.astype("Int64")
    chunk = chunk[(chunk["hour"] >= 0) & (chunk["hour"] <= 72)]
    if chunk.empty:
        return

    for feature in chunk["feature"].unique():
        feature_data = chunk[chunk["feature"] == feature]
        if feature_data.empty:
            continue
        agg_type = AGG_BY_FEATURE.get(feature)
        if agg_type == "mean":
            grouped = (
                feature_data.groupby(["stay_id", "hour"])[value_col]
                .agg(["sum", "count"])
            )
            _update_mean(mean_accum, feature, grouped)
        elif agg_type == "min":
            grouped = (
                feature_data.groupby(["stay_id", "hour"])[value_col]
                .min()
                .to_frame("value")
            )
            _update_min(min_accum, feature, grouped)
        elif agg_type == "max":
            grouped = (
                feature_data.groupby(["stay_id", "hour"])[value_col]
                .max()
                .to_frame("value")
            )
            _update_max(max_accum, feature, grouped)
        elif agg_type == "sum":
            grouped = (
                feature_data.groupby(["stay_id", "hour"])[value_col]
                .sum()
                .to_frame("value")
            )
            _update_sum(sum_accum, feature, grouped)


def _read_chunks(file_path: str, usecols: List[str], chunksize: int) -> Iterable[pd.DataFrame]:
    return pd.read_csv(file_path, usecols=usecols, chunksize=chunksize)


ARTERIAL_SPECIMEN_ITEMID = 52033
ARTERIAL_BG_LAB_ITEMIDS = {50821, 50818}


def _collect_arterial_specimen_ids(labevents_path: str, chunksize: int) -> set:
    arterial_ids: set = set()
    for chunk in _read_chunks(
        labevents_path,
        usecols=["specimen_id", "itemid", "value"],
        chunksize=chunksize,
    ):
        spec = chunk[chunk["itemid"] == ARTERIAL_SPECIMEN_ITEMID]
        if spec.empty:
            continue
        is_art = spec["value"].astype(str).str.strip().str.upper() == "ART."
        arterial_ids.update(spec.loc[is_art, "specimen_id"].dropna().astype("int64").tolist())
    return arterial_ids


def _filter_arterial_po2_labs(chunk: pd.DataFrame, arterial_specimen_ids: set) -> pd.DataFrame:
    if chunk.empty or "specimen_id" not in chunk.columns:
        return chunk
    bg_mask = chunk["itemid"].isin(ARTERIAL_BG_LAB_ITEMIDS)
    if not bg_mask.any():
        return chunk
    spec_ids = pd.to_numeric(chunk["specimen_id"], errors="coerce")
    keep = (~bg_mask) | spec_ids.isin(arterial_specimen_ids)
    return chunk.loc[keep].copy()


def _attach_stay_id_for_labs(
    chunk: pd.DataFrame,
    icu_stays: pd.DataFrame,
    time_col: str,
) -> pd.DataFrame:
    if chunk.empty:
        return chunk
    if "subject_id" not in chunk.columns or "hadm_id" not in chunk.columns:
        return pd.DataFrame()

    chunk[time_col] = pd.to_datetime(chunk[time_col], errors="coerce")
    chunk = chunk.dropna(subset=[time_col])
    if chunk.empty:
        return chunk

    merged = chunk.merge(icu_stays, on=["subject_id", "hadm_id"], how="inner")
    if merged.empty:
        return merged

    merged = merged[
        (merged[time_col] >= merged["intime"]) & (merged[time_col] <= merged["outtime"])
    ]
    return merged


def _process_inputevents_chunk(
    chunk: pd.DataFrame,
    intime_map: pd.Series,
    stay_id_set: set,
    itemid_to_features: Dict[int, List[str]],
    max_accum: Dict[str, pd.DataFrame],
) -> None:
    chunk = chunk[chunk["stay_id"].isin(stay_id_set)]
    if chunk.empty:
        return

    chunk = chunk[chunk["itemid"].isin(itemid_to_features.keys())]
    if chunk.empty:
        return

    chunk["rate"] = pd.to_numeric(chunk["rate"], errors="coerce")
    chunk = chunk.dropna(subset=["rate"])
    if chunk.empty:
        return

    chunk["rate"] = chunk["rate"].where((chunk["rate"] >= 0) & (chunk["rate"] <= VASO_MAX_RATE))
    chunk = chunk.dropna(subset=["rate"])
    if chunk.empty:
        return

    chunk["starttime"] = pd.to_datetime(chunk["starttime"], errors="coerce")
    chunk["endtime"] = pd.to_datetime(chunk["endtime"], errors="coerce")
    chunk["endtime"] = chunk["endtime"].fillna(chunk["starttime"])
    chunk = chunk.dropna(subset=["starttime", "endtime"])
    if chunk.empty:
        return

    chunk["feature"] = chunk["itemid"].map(itemid_to_features)
    chunk = chunk.explode("feature")
    chunk = chunk.dropna(subset=["feature"])

    for feature in chunk["feature"].unique():
        if feature in RANGE_LIMITS:
            lower, upper = RANGE_LIMITS[feature]
            mask = chunk["feature"] == feature
            chunk.loc[mask, "rate"] = chunk.loc[mask, "rate"].where(
                (chunk.loc[mask, "rate"] >= lower) & (chunk.loc[mask, "rate"] <= upper)
            )

    chunk = chunk.dropna(subset=["rate"])
    if chunk.empty:
        return

    chunk["intime"] = chunk["stay_id"].map(intime_map)
    chunk = chunk.dropna(subset=["intime"])
    if chunk.empty:
        return

    start_hours = ((chunk["starttime"] - chunk["intime"]).dt.total_seconds() // 3600).astype(int)
    end_hours = ((chunk["endtime"] - chunk["intime"]).dt.total_seconds() // 3600).astype(int)

    start_hours = start_hours.clip(lower=0)
    end_hours = end_hours.clip(upper=72)
    valid_mask = end_hours >= start_hours
    if not valid_mask.any():
        return

    chunk = chunk.loc[valid_mask].copy()
    start_hours = start_hours.loc[valid_mask]
    end_hours = end_hours.loc[valid_mask]

    counts = (end_hours - start_hours + 1).astype(int)
    if counts.sum() == 0:
        return

    stay_ids = chunk["stay_id"].to_numpy()
    features = chunk["feature"].to_numpy()
    rates = chunk["rate"].to_numpy()

    expanded_stay = np.repeat(stay_ids, counts)
    expanded_feature = np.repeat(features, counts)
    expanded_rate = np.repeat(rates, counts)
    expanded_hour = np.concatenate(
        [np.arange(s, e + 1, dtype=int) for s, e in zip(start_hours, end_hours)]
    )

    expanded = pd.DataFrame(
        {
            "stay_id": expanded_stay,
            "hour": expanded_hour,
            "feature": expanded_feature,
            "value": expanded_rate,
        }
    )

    for feature in expanded["feature"].unique():
        feature_data = expanded[expanded["feature"] == feature]
        grouped = (
            feature_data.groupby(["stay_id", "hour"])["value"]
            .max()
            .to_frame("value")
        )
        _update_max(max_accum, feature, grouped)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract hourly features for IOC-MT")
    parser.add_argument("--base-path", default=DEFAULT_BASE_PATH)
    parser.add_argument("--cohort", default="final_cohort.csv")
    parser.add_argument("--output", default="mimiciv_features_hourly_72h.csv")
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    args = parser.parse_args()

    base_path = args.base_path
    icu_dir = _resolve_dir(base_path, ["mimic_icu", "icu"])
    hosp_dir = _resolve_dir(base_path, ["mimic_hosp", "hosp", "mimic_core"])

    icustays_path = _resolve_csv(icu_dir, "icustays")
    cohort_path = args.cohort

    cohort_df = pd.read_csv(cohort_path, usecols=["stay_id"])
    cohort_df = cohort_df.dropna(subset=["stay_id"])\
        .astype({"stay_id": "int64"})
    stay_ids = cohort_df["stay_id"].unique().tolist()
    stay_id_set = set(stay_ids)

    icu_df = pd.read_csv(
        icustays_path,
        usecols=["stay_id", "subject_id", "hadm_id", "intime", "outtime"],
    )
    icu_df = icu_df[icu_df["stay_id"].isin(stay_id_set)]
    icu_df["intime"] = pd.to_datetime(icu_df["intime"], errors="coerce")
    icu_df["outtime"] = pd.to_datetime(icu_df["outtime"], errors="coerce")
    icu_df = icu_df.dropna(subset=["intime", "outtime"])
    intime_map = icu_df.set_index("stay_id")["intime"]

    mean_accum: Dict[str, pd.DataFrame] = {}
    min_accum: Dict[str, pd.DataFrame] = {}
    max_accum: Dict[str, pd.DataFrame] = {}
    sum_accum: Dict[str, pd.DataFrame] = {}

    chartevent_features = [
        "hr",
        "sbp",
        "dbp",
        "map",
        "rr",
        "spo2",
        "temp",
        "gcs_motor",
        "gcs_verbal",
        "gcs_eye",
        "po2",
        "pco2",
        "mech_vent",
        "fio2",
        "peep",
    ]
    labevent_features = [
        "ph",
        "po2",
        "pco2",
        "lactate",
        "wbc",
        "platelet",
        "hemoglobin",
        "hematocrit",
        "creatinine",
        "bun",
        "bilirubin_total",
        "alt",
        "ast",
        "albumin",
        "pt",
        "ptt",
        "inr",
        "glucose",
        "aniongap",
        "sodium",
        "potassium",
        "chloride",
        "calcium",
        "bicarbonate",
    ]
    inputevent_features = [
        "rate_norepi",
        "rate_epi",
        "rate_dopa",
        "rate_dobuta",
        "rate_phenyl",
        "rate_vaso",
    ]
    outputevent_features = ["urine_output"]

    chartevent_itemids = _build_itemid_to_features(chartevent_features)
    labevent_itemids = _build_itemid_to_features(labevent_features)
    inputevent_itemids = _build_itemid_to_features(inputevent_features)
    outputevent_itemids = _build_itemid_to_features(outputevent_features)

    chartevents_path = _resolve_csv(icu_dir, "chartevents")
    labevents_path = _resolve_csv(hosp_dir, "labevents")
    inputevents_path = _resolve_csv(icu_dir, "inputevents")
    outputevents_path = _resolve_csv(icu_dir, "outputevents")

    for source in (chartevents_path, labevents_path, inputevents_path, outputevents_path):
        if not os.path.isfile(source):
            raise FileNotFoundError(source)

    if os.path.isfile(chartevents_path):
        print(f"Reading chartevents from {chartevents_path}")
        for chunk in _read_chunks(
            chartevents_path,
            usecols=["stay_id", "itemid", "charttime", "valuenum"],
            chunksize=args.chunksize,
        ):
            _process_chunk(
                chunk,
                time_col="charttime",
                value_col="valuenum",
                intime_map=intime_map,
                stay_id_set=stay_id_set,
                itemid_to_features=chartevent_itemids,
                mean_accum=mean_accum,
                min_accum=min_accum,
                max_accum=max_accum,
                sum_accum=sum_accum,
            )

    if os.path.isfile(labevents_path):
        print(f"Collecting arterial blood-gas specimen IDs from {labevents_path}")
        arterial_specimen_ids = _collect_arterial_specimen_ids(labevents_path, args.chunksize)
        print(f"Reading labevents from {labevents_path}")
        for chunk in _read_chunks(
            labevents_path,
            usecols=["subject_id", "hadm_id", "specimen_id", "itemid", "charttime", "valuenum"],
            chunksize=args.chunksize,
        ):
            chunk = _filter_arterial_po2_labs(chunk, arterial_specimen_ids)
            if chunk.empty:
                continue
            labs_chunk = _attach_stay_id_for_labs(chunk, icu_df, time_col="charttime")
            if labs_chunk.empty:
                continue
            _process_chunk(
                labs_chunk,
                time_col="charttime",
                value_col="valuenum",
                intime_map=intime_map,
                stay_id_set=stay_id_set,
                itemid_to_features=labevent_itemids,
                mean_accum=mean_accum,
                min_accum=min_accum,
                max_accum=max_accum,
                sum_accum=sum_accum,
            )

    if os.path.isfile(inputevents_path):
        print(f"Reading inputevents from {inputevents_path}")
        for chunk in _read_chunks(
            inputevents_path,
            usecols=["stay_id", "itemid", "starttime", "endtime", "rate"],
            chunksize=args.chunksize,
        ):
            _process_inputevents_chunk(
                chunk,
                intime_map=intime_map,
                stay_id_set=stay_id_set,
                itemid_to_features=inputevent_itemids,
                max_accum=max_accum,
            )

    if os.path.isfile(outputevents_path):
        print(f"Reading outputevents from {outputevents_path}")
        for chunk in _read_chunks(
            outputevents_path,
            usecols=["stay_id", "itemid", "charttime", "value"],
            chunksize=args.chunksize,
        ):
            _process_chunk(
                chunk,
                time_col="charttime",
                value_col="value",
                intime_map=intime_map,
                stay_id_set=stay_id_set,
                itemid_to_features=outputevent_itemids,
                mean_accum=mean_accum,
                min_accum=min_accum,
                max_accum=max_accum,
                sum_accum=sum_accum,
            )

    hours = list(range(0, 73))
    base_index = pd.MultiIndex.from_product([stay_ids, hours], names=["stay_id", "hour"])
    result = pd.DataFrame(index=base_index)

    for feature, df in mean_accum.items():
        value = df["sum"] / df["count"]
        result[feature] = value
    for feature, df in min_accum.items():
        result[feature] = df["value"]
    for feature, df in max_accum.items():
        result[feature] = df["value"]
    for feature, df in sum_accum.items():
        result[feature] = df["value"]

    if all(col in result.columns for col in ["gcs_motor", "gcs_verbal", "gcs_eye"]):
        result["gcs_total"] = result[["gcs_motor", "gcs_verbal", "gcs_eye"]].sum(
            axis=1, min_count=3
        )

    if "po2" in result.columns and "fio2" in result.columns:
        fio2_safe = result["fio2"].where(result["fio2"] > 0, np.nan)
        result["pao2fio2"] = result["po2"] / (fio2_safe / 100)
        result["pao2fio2"] = result["pao2fio2"].clip(lower=0, upper=1000)

    ordered_features = [
        "hr",
        "sbp",
        "dbp",
        "map",
        "rr",
        "spo2",
        "temp",
        "gcs_motor",
        "gcs_verbal",
        "gcs_eye",
        "gcs_total",
        "ph",
        "po2",
        "pco2",
        "pao2fio2",
        "lactate",
        "wbc",
        "platelet",
        "hemoglobin",
        "hematocrit",
        "creatinine",
        "bun",
        "bilirubin_total",
        "alt",
        "ast",
        "albumin",
        "pt",
        "ptt",
        "inr",
        "glucose",
        "aniongap",
        "sodium",
        "potassium",
        "chloride",
        "calcium",
        "bicarbonate",
        "rate_norepi",
        "rate_epi",
        "rate_dopa",
        "rate_dobuta",
        "rate_phenyl",
        "rate_vaso",
        "urine_output",
        "mech_vent",
        "fio2",
        "peep",
    ]
    for feature in ordered_features:
        if feature not in result.columns:
            result[feature] = np.nan

    result = result.reset_index()
    result = result[["stay_id", "hour"] + ordered_features]
    result = result.replace([np.inf, -np.inf], np.nan)
    result.to_csv(args.output, index=False)
    print(f"saved: {args.output} ({len(result)} rows)")


if __name__ == "__main__":
    main()
