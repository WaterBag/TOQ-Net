"""MIMIC-IV source identifiers, ranges and hourly reductions (Table S2)."""
import os


ITEMID_MAP = {
    # --- Vitals ---
    "hr": [220045],
    "sbp": [220179, 220050],
    "dbp": [220180, 220051],
    "map": [220181, 220052, 225312],
    "rr": [220210, 224690],
    "spo2": [220277],
    "temp": [223761, 223762],

    # --- Components of the GCS assessment ---
    "gcs_motor": [223901],
    "gcs_verbal": [223900],
    "gcs_eye": [220739],

    # --- Blood Gas ---
    "ph": [50820],
    "po2": [50821, 220224],
    "pco2": [50818, 220235],

    # --- Labs ---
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
    "pt": [51274],
    "ptt": [51275],
    "inr": [51237],
    "glucose": [50931, 50809],
    "aniongap": [50868],
    "sodium": [50983, 50824],
    "potassium": [50971, 50822],
    "chloride": [50902, 50806],
    "calcium": [50893],
    "bicarbonate": [50882],

    "fio2": [223835],
    "airway": [226732, 223849, 229314],
    "specimen": [52033],
    "lab_fio2": [50816],
    "urine_output": [
        226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567,
        226557, 226558, 227488, 227489,
    ],
}
DRUGS = [221653, 221662, 221289, 221906]

MIN_FEATURES = {
    "sbp", "dbp", "map", "spo2", "po2", "ph", "platelet",
    "hemoglobin", "hematocrit", "bicarbonate",
}
MAX_FEATURES = {
    "hr", "rr", "temp", "lactate", "creatinine", "bun", "bilirubin_total",
    "alt", "ast", "wbc", "pt", "ptt", "inr", "glucose", "aniongap",
}
MEAN_FEATURES = {"sodium", "potassium", "chloride", "calcium", "pco2"}
AGG_BY_FEATURE = {
    **{k: "mean" for k in MEAN_FEATURES},
    **{k: "min" for k in MIN_FEATURES},
    **{k: "max" for k in MAX_FEATURES},
}

RANGE_LIMITS = {
    # --- Vitals ---
    "hr": (0, 300),
    "sbp": (1, 400),
    "dbp": (1, 300),
    "map": (1, 300),
    "rr": (0, 100),
    "spo2": (0, 100),
    "temp": (20, 45),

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
}


def _resolve_dir(base_path: str, candidates: list[str]) -> str:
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
