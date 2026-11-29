"""Supplementary Table S7 from private first-observation summaries."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cohorts = ("mimic", "eicu", "amsterdam")
    for name in (*cohorts, "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    frames = {name: pd.read_csv(getattr(args, name)) for name in cohorts}
    rows = []
    for feature in frames["mimic"].columns:
        groups = [frame[feature].dropna() for frame in frames.values()]
        p = kruskal(*groups).pvalue
        for cohort, values in zip(cohorts, groups):
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            rows.append(dict(feature=feature, cohort=cohort, n=len(values), q1=q1,
                             median=median, q3=q3, kruskal_wallis_p=p))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
