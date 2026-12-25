"""Derive MIMIC Sepsis-3, ventilation intervals and urine coverage origins."""
import argparse
from pathlib import Path

import duckdb
from .mimic_mapping import _resolve_csv, _resolve_dir


TABLES = {
    "icu": ["chartevents", "icustays", "inputevents", "outputevents"],
    "hosp": ["labevents", "microbiologyevents", "prescriptions"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sql = Path(__file__).with_name("sql")
    with duckdb.connect() as conn:
        conn.execute("CREATE SCHEMA mimiciv_derived")
        for section, names in TABLES.items():
            folder = _resolve_dir(str(args.db_root), [section, "mimic_" + section])
            conn.execute(f"CREATE SCHEMA mimiciv_{section}")
            for name in names:
                path = Path(_resolve_csv(folder, name))
                if not path.is_file():
                    raise FileNotFoundError(path)
                literal = path.as_posix().replace("'", "''")
                conn.execute(f"CREATE VIEW mimiciv_{section}.{name} AS "
                             f"SELECT * FROM read_csv_auto('{literal}', header=true)")
        for name in ("sepsis_prerequisites", "suspicion_of_infection", "sepsis3"):
            conn.execute((sql / (name + ".sql")).read_text(encoding="utf-8"))
        conn.table("mimiciv_derived.sepsis3").write_csv(str(args.output), header=True)
        for name in ("icustay_times", "ventilation"):
            conn.table(f"mimiciv_derived.{name}").write_csv(
                str(args.output.with_name(f"{name}.csv")), header=True)


if __name__ == "__main__":
    main()
