import argparse

import numpy as np
import pandas as pd


DEFAULT_INPUT = "mimiciv_features_hourly.csv"
DEFAULT_OUTPUT = "mimiciv_sofa_hourly.csv"

NORMAL_DEFAULTS = {
    "pao2fio2": 500.0,
    "platelet": 250.0,
    "bilirubin_total": 0.6,
    "map": 80.0,
    "gcs_motor": 6.0,
    "gcs_verbal": 5.0,
    "gcs_eye": 4.0,
    "gcs_total": 15.0,
    "creatinine": 0.8,
    "urine_output": 100.0,
    "rate_norepi": 0.0,
    "rate_epi": 0.0,
    "rate_dopa": 0.0,
    "rate_dobuta": 0.0,
    "mech_vent": 0.0,
}

SOFA_FEATURES = list(NORMAL_DEFAULTS.keys())
RAW_RATIO_COMPONENTS = ["po2", "fio2", "sbp", "dbp", "gcs_motor", "gcs_verbal", "gcs_eye"]


def _ensure_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    return df


def _apply_forward_fill(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    unique_cols = list(dict.fromkeys(columns))
    df[unique_cols] = df.groupby("stay_id", sort=False)[unique_cols].ffill()
    return df


def _apply_default_fill(df: pd.DataFrame, defaults: dict[str, float]) -> pd.DataFrame:
    for col, value in defaults.items():
        df[col] = df[col].fillna(value)
    return df


def _recalculate_pao2fio2(df: pd.DataFrame) -> pd.DataFrame:
    ratio = df["po2"] / (df["fio2"] / 100.0)
    df["pao2fio2"] = df["pao2fio2"].fillna(ratio)
    return df


def _impute_map(df: pd.DataFrame) -> pd.DataFrame:
    map_from_bp = (df["sbp"] + 2 * df["dbp"]) / 3
    df["map"] = df["map"].fillna(map_from_bp)
    return df


def _score_resp(df: pd.DataFrame) -> pd.Series:
    pao2fio2 = df["pao2fio2"]
    mech_vent = df["mech_vent"]
    score = np.zeros(len(df), dtype=int)
    score = np.where((pao2fio2 < 100) & (mech_vent == 1), 4, score)
    score = np.where((pao2fio2 < 200) & (mech_vent == 1) & (score == 0), 3, score)
    score = np.where((pao2fio2 < 300) & (score == 0), 2, score)
    score = np.where((pao2fio2 < 400) & (score == 0), 1, score)
    return pd.Series(score, index=df.index)


def _score_coag(df: pd.DataFrame) -> pd.Series:
    platelet = df["platelet"]
    score = np.zeros(len(df), dtype=int)
    score = np.where(platelet < 20, 4, score)
    score = np.where((platelet < 50) & (score == 0), 3, score)
    score = np.where((platelet < 100) & (score == 0), 2, score)
    score = np.where((platelet < 150) & (score == 0), 1, score)
    return pd.Series(score, index=df.index)


def _score_liver(df: pd.DataFrame) -> pd.Series:
    bilirubin = df["bilirubin_total"]
    score = np.zeros(len(df), dtype=int)
    score = np.where(bilirubin > 12.0, 4, score)
    score = np.where((bilirubin > 6.0) & (score == 0), 3, score)
    score = np.where((bilirubin > 2.0) & (score == 0), 2, score)
    score = np.where((bilirubin > 1.2) & (score == 0), 1, score)
    return pd.Series(score, index=df.index)


def _score_cv(df: pd.DataFrame) -> pd.Series:
    dopamine = df["rate_dopa"]
    epi = df["rate_epi"]
    norepi = df["rate_norepi"]
    dobuta = df["rate_dobuta"]
    map_val = df["map"]

    score = np.zeros(len(df), dtype=int)
    score = np.where((dopamine > 15) | (epi > 0.1) | (norepi > 0.1), 4, score)
    score = np.where(
        (
            (dopamine > 5)
            | ((epi > 0) & (epi <= 0.1))
            | ((norepi > 0) & (norepi <= 0.1))
        )
        & (score == 0),
        3,
        score,
    )
    score = np.where(((dopamine > 0) & (dopamine <= 5) | (dobuta > 0)) & (score == 0), 2, score)
    score = np.where((map_val < 70) & (score == 0), 1, score)
    return pd.Series(score, index=df.index)


def _score_cns(df: pd.DataFrame) -> pd.Series:
    mech_vent = df["mech_vent"]
    gcs_motor = df["gcs_motor"]
    gcs_verbal = df["gcs_verbal"]
    gcs_eye = df["gcs_eye"]
    derived_total = gcs_motor + gcs_verbal + gcs_eye
    gcs_total = df["gcs_total"].fillna(derived_total)
    gcs_adjusted = np.where(mech_vent == 1, gcs_motor + 5 + gcs_eye, gcs_total)
    gcs_adjusted = np.clip(gcs_adjusted, 0, 15)
    gcs = pd.Series(gcs_adjusted, index=df.index)
    score = np.zeros(len(df), dtype=int)
    score = np.where(gcs < 6, 4, score)
    score = np.where((gcs < 10) & (score == 0), 3, score)
    score = np.where((gcs < 13) & (score == 0), 2, score)
    score = np.where((gcs < 15) & (score == 0), 1, score)
    return pd.Series(score, index=df.index)


def _score_renal(df: pd.DataFrame) -> pd.Series:
    creatinine = df["creatinine"]
    urine = df["urine_output"]

    creat_score = np.zeros(len(df), dtype=int)
    creat_score = np.where(creatinine > 5.0, 4, creat_score)
    creat_score = np.where((creatinine > 3.5) & (creat_score == 0), 3, creat_score)
    creat_score = np.where((creatinine > 2.0) & (creat_score == 0), 2, creat_score)
    creat_score = np.where((creatinine > 1.2) & (creat_score == 0), 1, creat_score)

    urine_24h = (
        df.groupby("stay_id", sort=False)["urine_output"]
        .rolling(window=24, min_periods=24)
        .sum()
        .reset_index(level=0, drop=True)
    )
    urine_score = np.zeros(len(df), dtype=int)
    urine_score = np.where(urine_24h < 200, 4, urine_score)
    urine_score = np.where((urine_24h < 500) & (urine_score == 0), 3, urine_score)

    hour = df["hour"]
    urine_score = np.where(hour < 24, 0, urine_score)

    return pd.Series(np.maximum(creat_score, urine_score), index=df.index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate hourly SOFA scores")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = df.sort_values(["stay_id", "hour"])

    df = _ensure_numeric(df, SOFA_FEATURES + RAW_RATIO_COMPONENTS + ["hour"])
    df = _apply_forward_fill(df, SOFA_FEATURES + RAW_RATIO_COMPONENTS)
    df = _impute_map(df)
    df["fio2"] = df["fio2"].fillna(21.0)
    df = _recalculate_pao2fio2(df)
    defaults_without_gcs_total = {k: v for k, v in NORMAL_DEFAULTS.items() if k != "gcs_total"}
    df = _apply_default_fill(df, defaults_without_gcs_total)

    df["sofa_resp"] = _score_resp(df)
    df["sofa_coag"] = _score_coag(df)
    df["sofa_liver"] = _score_liver(df)
    df["sofa_cv"] = _score_cv(df)
    df["sofa_cns"] = _score_cns(df)
    df["sofa_renal"] = _score_renal(df)

    df["sofa_total"] = (
        df["sofa_resp"]
        + df["sofa_coag"]
        + df["sofa_liver"]
        + df["sofa_cv"]
        + df["sofa_cns"]
        + df["sofa_renal"]
    )

    out = df[[
        "stay_id",
        "hour",
        "sofa_resp",
        "sofa_coag",
        "sofa_liver",
        "sofa_cv",
        "sofa_cns",
        "sofa_renal",
        "sofa_total",
    ]]
    out.to_csv(args.output, index=False)
    print(f"saved: {args.output} ({len(out)} rows)")


if __name__ == "__main__":
    main()
