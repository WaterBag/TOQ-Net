import argparse
import os

import pandas as pd
from .mimic_mapping import _resolve_csv

DEFAULT_BASE_PATH = "data/mimiciv"


def _resolve_dir(base_path: str, candidates: list[str]) -> str:
    for name in candidates:
        path = os.path.join(base_path, name)
        if os.path.isdir(path):
            return path
    return os.path.join(base_path, candidates[0])

def main():
    parser = argparse.ArgumentParser(description="Select Sepsis-3 cohort stay_id")
    parser.add_argument("--base-path", default=DEFAULT_BASE_PATH)
    parser.add_argument("--sepsis-file", default="sepsis3.csv")
    parser.add_argument("--output", default="final_cohort.csv")
    args = parser.parse_args()

    print("cohort...")
    base_path = args.base_path
    derived_dir = _resolve_dir(base_path, ["mimic_derived"])
    icu_dir = _resolve_dir(base_path, ["mimic_icu", "icu"])
    hosp_dir = _resolve_dir(base_path, ["mimic_core", "hosp", "mimic_hosp"])

    sepsis_source = args.sepsis_file
    if not os.path.isfile(sepsis_source):
        sepsis_source = os.path.join(derived_dir, args.sepsis_file)
    df_sepsis = pd.read_csv(sepsis_source)
    df_icu = pd.read_csv(_resolve_csv(icu_dir, "icustays"))
    df_pat = pd.read_csv(_resolve_csv(hosp_dir, "patients"))

    print(f"sepsis3 rows: {len(df_sepsis)}")

    sepsis_val = df_sepsis["sepsis3"].astype(str).str.lower().str.strip()
    positive = {"t", "true", "1", "yes", "y"}
    cohort = df_sepsis[sepsis_val.isin(positive)].copy()

    print(f"sepsis3='t': {len(cohort)}")
    if len(cohort) == 0:
        print("No rows matched sepsis3='t'; please inspect sepsis3.csv")
        raise ValueError("No eligible sepsis episodes")

    cohort = cohort.merge(df_icu, on=['subject_id', 'stay_id'], how='inner')
    cohort = cohort.merge(df_pat, on=['subject_id'], how='inner')

    before_age = len(cohort)
    cohort = cohort[(cohort['anchor_age'] >= 18) & (cohort['anchor_age'] <= 89)]

    before_los = len(cohort)
    cohort = cohort[cohort['los'] >= 2]

    before_first = len(cohort)
    cohort = cohort.sort_values('intime').groupby('subject_id').head(1)


    print(f"after clean: {len(cohort)}")

    output_file = args.output
    cohort[["stay_id"]].to_csv(output_file, index=False)
    print(f"saved: {output_file} ({len(cohort)} rows)")


if __name__ == "__main__":
    main()
