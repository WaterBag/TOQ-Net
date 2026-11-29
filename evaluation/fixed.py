"""Evaluate a frozen model using aligned, patient-level resamples."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .clinical import ORG, calibration, decision_curves
from .metrics import choose_thresholds, metrics
from .reclassification import aggregate


def read_prediction(path):
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    p, y, m = d["prob"], d["target"], d["mask"]
    if m.dtype != bool or p.shape != (*m.shape, 6) or y.shape != p.shape:
        raise ValueError("Inconsistent query dimensions")
    if m.shape[1] != 72 - int(d["horizon"]) or not np.all(m.any(axis=1)):
        raise ValueError("Invalid query range or empty stay")
    if len(d["ids"]) != len(p) or len(np.unique(d["ids"])) != len(p):
        raise ValueError("Expected one unique stay per patient")
    if not np.isin(y, (0, 1)).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid binary target or probability")
    if d["observed"].dtype != bool or d["observed"].shape != p.shape:
        raise ValueError("Invalid target-hour observation mask")
    return d


def weights(n, dataset, bootstrap=False):
    count, seed = (5000, 20261117) if bootstrap else (1000, 20261116)
    code = ["mimic", "eicu", "amsterdam"].index(dataset)
    w = np.zeros((count + 1, n), dtype=np.uint8)
    w[0] = 1
    for i in range(count):
        rng = np.random.default_rng(np.random.SeedSequence([seed, code, i]))
        if bootstrap:
            counts = np.bincount(rng.integers(n, size=n), minlength=n)
            if counts.max() > 255:
                raise OverflowError("Patient multiplicity exceeded storage capacity")
            w[i + 1] = counts
        else:
            w[i + 1, rng.choice(n, int(.8 * n), replace=False)] = 1
    return w


def summary(path, columns, values, boot=None):
    rows = []
    for i, name in enumerate(columns):
        v = values[1:, i]
        v = v[np.isfinite(v)]
        row = dict(metric=name, full=values[0, i], valid_subsamples=len(v),
                   mean=v.mean() if len(v) else np.nan,
                   sd=v.std(ddof=1) if len(v) > 1 else np.nan)
        if boot is not None:
            b = boot[1:, i]
            b = b[np.isfinite(b)]
            row["valid_bootstraps"] = len(b)
            row["ci_low"], row["ci_high"] = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prediction", "validation", "reference", "out-dir"):
        parser.add_argument("--" + key, required=key != "reference", type=Path)
    parser.add_argument("--hourly", action="store_true")
    args = parser.parse_args()
    d, v = read_prediction(args.prediction), read_prediction(args.validation)
    ds = str(d["dataset"])
    if str(v["split"]) != "val" or str(v["dataset"]) != "mimic":
        raise ValueError("Select operating thresholds on MIMIC validation only")
    if str(d["split"]) != ("test" if ds == "mimic" else "all"):
        raise ValueError("Use held-out MIMIC or the entire external cohort")
    if ds == "mimic" and np.intersect1d(v["ids"], d["ids"]).size:
        raise ValueError("Overlapping validation and test stays")
    if any(v[k] != d[k] for k in ("model", "horizon", "checkpoint_sha256")):
        raise ValueError("Validation and evaluation require the same fixed checkpoint")
    out = args.out_dir
    out.mkdir(exist_ok=True, parents=True)
    thresholds = [choose_thresholds(v["target"][:, :, o][v["mask"]],
                                    v["prob"][:, :, o][v["mask"]])["specificity_95"] for o in range(6)]
    pd.DataFrame(dict(organ=ORG, threshold=thresholds)).to_csv(out/"thresholds.csv", index=False)
    sw = weights(len(d["ids"]), ds)
    full = metrics(d, sw)
    names = [f"{scope}_{metric}" for scope in ORG + ["macro", "micro"] for metric in ("auroc", "auprc")]
    summary(out/"discrimination.csv", names, full)
    summary(out/"observed_only.csv", names, metrics(d, sw, d["observed"]))
    if args.hourly:
        result = [metrics({k: d[k][:, i:i+1] for k in ("target", "prob", "mask")}, sw, micro=False)
                  for i in range(d["mask"].shape[1])]
        np.save(out/"hourly.npy", np.stack(result, axis=1))
    calibration(d, sw, thresholds, out)
    cal = np.load(out / "calibration.npy")
    labels = [f"{scope}_{metric}" for scope in ORG + ["overall"] for metric in ("brier", "ece")]
    summary(out / "calibration_summary.csv", labels, cal.reshape(len(sw), -1))
    with np.load(out / "clinical_specificity_95.npz") as clinical:
        operating = np.column_stack([clinical["macro"], clinical["false_positive_alerts_per_1000_icu_hours"]])
    summary(out / "operating_summary.csv",
            ["sensitivity", "specificity", "ppv", "npv", "f1", "false_alerts_per_1000_query_hours"],
            operating)
    decision_curves(d, out)
    if args.reference:
        ref = read_prediction(args.reference)
        for key in ("dataset", "split", "horizon", "ids", "target", "mask", "observed"):
            if not np.array_equal(ref[key], d[key]):
                raise ValueError(f"Paired predictions differ in {key}")
        bw = weights(len(d["ids"]), ds, bootstrap=True)
        ap = list(range(1, 14, 2))
        difference = full[:, ap] - metrics(ref, sw, micro=False)[:, ap]
        boot = (metrics(d, bw, micro=False) - metrics(ref, bw, micro=False))[:, ap]
        summary(out/"paired_auprc.csv", [names[i] for i in ap], difference, boot)
        delta = d["prob"].astype(float) - ref["prob"].astype(float)
        event = d["target"].astype(bool) & d["mask"][:, :, None]
        nonevent = ~d["target"].astype(bool) & d["mask"][:, :, None]
        stats = np.stack([event.sum(1), nonevent.sum(1), ((delta>0)&event).sum(1),
                          ((delta<0)&event).sum(1), ((delta>0)&nonevent).sum(1),
                          ((delta<0)&nonevent).sum(1), (delta*event).sum(1), (delta*nonevent).sum(1)], axis=-1)
        labels = [f"{scope}_{metric}" for scope in ORG + ["macro", "micro"] for metric in
                  ("cnri", "cnri_event", "cnri_nonevent", "idi", "idi_event", "idi_nonevent")]
        summary(out/"reclassification.csv", labels, aggregate(sw, stats).reshape(len(sw), -1),
                aggregate(bw, stats).reshape(len(bw), -1))


if __name__ == "__main__":
    main()
