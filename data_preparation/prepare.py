"""Build a 72-hour study packet and a separate measurement-time Table S7 summary."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import ORIG38 as FEATURES
from .targets import point_targets
from .urine import urine_arrays

HOURS = np.arange(1, 73)
BASELINE = ["hr", "map", "rr", "gcs", "pao2fio2", "lactate", "wbc", "hemoglobin",
            "platelet", "bilirubin_total", "creatinine", "bun"]


def grade(values, thresholds, lower=False):
    """Compare the last observation with thresholds in measurement precision."""
    latest = pd.DataFrame(values).ffill(axis=1).to_numpy()
    cuts = np.asarray(thresholds, dtype=latest.dtype)
    passed = latest[..., None] < cuts if lower else latest[..., None] >= cuts
    return passed.sum(axis=2).astype(np.int8)


def renal(creatinine, urine):
    """Return the enrollment grade and the final grade with evidence-based updates."""
    cr = grade(creatinine, [1.2, 2, 3.5, 5])
    eligible = np.isfinite(urine) & (HOURS >= 24)
    u = np.select([eligible & (urine < 200), eligible & (urine < 500)], [4, 3], 0)
    base = np.maximum(cr, u).astype(np.int8)
    update = np.isfinite(creatinine) | eligible
    score = base.copy()
    for t in range(1, 72):
        score[:, t] = np.where(update[:, t], base[:, t], score[:, t - 1])
    return base, score


def scores(core, values, urine, visible=False):
    platelet = grade(values[:, :, 16], [150, 100, 50, 20], lower=True)
    liver = grade(values[:, :, 31], [1.2, 2, 6, 12])
    base, kidney = renal(values[:, :, 18], urine)
    suffix = "_available" if visible else ""
    resp, cv, cns = (core[key + suffix] for key in ("resp", "cv", "cns"))
    sofa = np.stack([resp, platelet, liver, cv, cns, kidney], axis=2)
    if sofa.shape != (len(values), 72, 6) or not np.isin(sofa, range(5)).all():
        raise ValueError("Invalid hourly SOFA grades")
    return sofa.astype(np.int8), base


def first24(raw):
    """First nonmissing hourly aggregate in original units on the measurement clock."""
    indices = [FEATURES.index(name) for name in BASELINE]
    values = raw[:, :24, indices]
    frame = pd.DataFrame(values.reshape(-1, len(indices)), columns=BASELINE)
    return frame.groupby(np.repeat(np.arange(len(raw)), 24), sort=False).first()


def assemble(dataset, core):
    ids, fu = core["ids"], core["fu"]
    raw = core["raw"]
    if (raw.shape != (len(ids), 72, 38) or core["x"].shape != raw.shape
            or len(np.unique(ids)) != len(ids) or not np.isfinite(fu).all() or (fu < 5).any()):
        raise ValueError("Expected one aligned 72-hour grid per stay and at least 5 hours of follow-up")
    origin = core["first"] if dataset == "mimic" else None
    estimate, released, trend_estimate = urine_arrays(core["urine"], fu, origin)
    sofa, base = scores(core, raw, estimate)
    keep = np.ones(len(ids), dtype=bool)
    if dataset == "eicu":
        # Freeze entry on the original renal grade, including a partial last bin.
        total = sofa[:, :, :5].sum(axis=2) + base
        keep = ((total >= 2) & (HOURS - 1 < fu[:, None])).any(axis=1)
    packet = dict(ids=ids[keep], followup=fu[keep], sofa=sofa[keep],
                  features=np.asarray(FEATURES), dataset=dataset)
    x = core["x"][keep].astype(np.float32, copy=False)
    x[:, :, 36] = released[keep]
    x[:, :, 16] = raw[keep, :, 16]
    x[HOURS > packet["followup"][:, None]] = np.nan
    if dataset == "mimic":
        # The LR has a separate scoring history. Keep the full grid for its renal updates.
        visible = core["x"].copy()
        visible[:, :, 16] = x[:, :, 16]
        packet["trend_sofa"], _ = scores(core, visible, trend_estimate, visible=True)
        order = np.random.default_rng(11).permutation(len(ids))
        n_train, n_val = int(len(ids) * .7), int(len(ids) * .1)
        packet["train"], packet["val"], packet["test"] = np.split(order, [n_train, n_train + n_val])
    point_targets(packet["sofa"], packet["followup"], 4)
    return packet, x, first24(raw[keep, :24])


def training_stats(x, train):
    observed = x[train]
    mean = np.nanmean(observed, axis=(0, 1), dtype=np.float64)
    std = np.nanstd(observed, axis=(0, 1), dtype=np.float64)
    std[std <= 1.e-8] = 1.
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Each feature needs observations in complete MIMIC training hours")
    return mean, std


def write_packet(args, core):
    packet, x, summary = assemble(args.dataset, core)
    if args.dataset == "mimic":
        mean, std = training_stats(x, packet["train"])
        np.savez_compressed(args.work / "mimic_stats.npz", mean=mean, std=std, features=FEATURES)
    else:
        with np.load(args.stats) as stats:
            if list(stats["features"]) != FEATURES:
                raise ValueError("Feature order differs from MIMIC training")
            mean, std = stats["mean"], stats["std"]
    mask = np.isfinite(x)
    value = np.where(mask, np.clip((x - mean) / std, -5, 5), 0).astype(np.float32)
    summary.to_csv(args.work / "first24.csv", index=False)
    np.savez_compressed(args.output, value=value, mask=mask, **packet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["mimic", "eicu", "amsterdam"])
    for name in ("db-root", "work", "output", "cohort", "stats", "sepsis3"):
        parser.add_argument("--" + name, type=Path, required=name in ("db-root", "work", "output"))
    parser.add_argument("--chunk-size", type=int, default=1000000)
    args = parser.parse_args()
    required = {"mimic": ["cohort"], "eicu": ["stats"], "amsterdam": ["stats", "sepsis3"]}
    for name in required[args.dataset]:
        if getattr(args, name) is None:
            parser.error("missing --" + name)
    if args.dataset == "mimic":
        from .mimic_hourly import extract
    elif args.dataset == "eicu":
        from .eicu import extract
    else:
        from .amsterdam import extract
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_packet(args, extract(args))


if __name__ == "__main__":
    main()
