"""Sample-time eICU oxygenation grades and causal release-time input ratios."""

import numpy as np
import pandas as pd

from .eicu_events import HOURS, ff, invasive_at, respiration_score, scatter


def sp_indices(samples, sensors):
    """For each FiO2 row, all samples obtained 0..240 min later in the same stay."""
    skey = samples.pos.to_numpy("int64") * 5000 + samples.t.to_numpy("int64")
    fkey = sensors.pos.to_numpy("int64") * 5000 + sensors.t.to_numpy("int64")
    assert np.all(np.diff(skey) >= 0)
    start = np.searchsorted(skey, fkey)
    count = np.searchsorted(skey, fkey + 240, side="right") - start
    fi = np.repeat(np.arange(len(sensors), dtype=np.int32), count)
    si = (start[fi] + np.arange(len(fi)) - (np.cumsum(count) - count)[fi]).astype("int32")
    assert ((skey[si] >= fkey[fi]) & (skey[si] <= fkey[fi] + 240)).all()
    return si, fi


def pair_resp(fio, po, saturation, cutoff, air, support):
    """Pair samples only to prior FiO2 within 240 minutes, then apply release times."""
    n = len(cutoff)

    def keep(rows):
        return rows.loc[(rows.t >= 0) & (rows.t < 4320) & (rows.t < cutoff[rows.pos])].copy()

    fi = keep(fio).sort_values(["pos", "t", "num"]).reset_index(drop=True)
    blood = keep(po)
    blood["gas"] = True
    sat = keep(saturation[saturation.num.between(50, 100)])
    sat["gas"] = False
    sat["available"] = sat.t
    samples = pd.concat([blood, sat], ignore_index=True).sort_values(["pos", "t", "num"]).reset_index(drop=True)
    assert (fi.available >= fi.t).all() and (samples.available >= samples.t).all()
    # Ascending FiO2 row number represents closer preceding time, then larger
    # fraction for an exact-minute tie at that time.
    si, fi_ix = sp_indices(samples, fi)
    spos = samples.pos.to_numpy(int)
    st = samples.t.to_numpy(int)
    sh = spos * HOURS + st // 60
    gas = samples.gas.to_numpy(bool)
    s = samples.num.to_numpy(float)
    f = fi.num.to_numpy(float)
    assert (spos[si] == fi.pos.to_numpy(int)[fi_ix]).all()

    def score(rows, reference):
        active = reference[rows] >= 0
        selected = rows[active]
        denom = f[reference[selected]] / 100.
        values = np.where(gas[selected], np.clip(s[selected] / denom, 0., 1000.),
                          np.clip((s[selected] / denom - 64.) / .84, 0., 500.))
        return selected, values

    # Score each selected pair with support at that sample, then take the
    # worst grade and minimum ratio separately. Blood gases take priority.
    last = np.full(len(samples), -1, dtype=np.int32)
    np.maximum.at(last, si, fi_ix)
    selected, values = score(np.arange(len(samples)), last)
    grades = respiration_score(values, invasive_at(air, support, spos[selected], st[selected], 10**8))
    ratio = np.full((n, HOURS), np.nan)
    observed = np.full_like(ratio, np.nan)
    for take in (gas[selected], ~gas[selected]):
        i = selected[take]
        pf = scatter(n, spos[i], st[i] // 60, values[take], "min")
        grade = scatter(n, spos[i], st[i] // 60, grades[take], "max")
        observed = np.where(np.isfinite(ratio), observed, grade)
        ratio = np.where(np.isfinite(ratio), ratio, pf)
    filled = ff(observed, 0).astype(np.int8)

    # Every earlier candidate is eligible while a closer FiO2 is not yet
    # reported. New results affect only the current emission, never a past bin.
    report = np.maximum(samples.available.to_numpy(int)[si], fi.available.to_numpy(int)[fi_ix])
    eligible = report < np.minimum(cutoff[spos[si]], 4320)
    order = np.argsort(report // 60, kind="stable")
    order = order[eligible[order]]
    ends = np.searchsorted(report[order] // 60, np.arange(HOURS + 1))
    output = np.full((n, HOURS), np.nan)
    visible = np.full(len(samples), -1, dtype=np.int32)
    previous = np.full(n * HOURS, np.nan)
    sat_best = np.full_like(previous, np.nan)
    blood_rows = np.flatnonzero(gas)
    for now in range(HOURS):
        sel = order[ends[now]:ends[now + 1]]
        if not len(sel):
            continue
        assert ((report[sel] // 60) == now).all()
        np.maximum.at(visible, si[sel], fi_ix[sel])
        update = np.unique(si[sel])
        dest = np.unique(sh[update])
        blood_grid = np.full_like(previous, np.nan)
        i, vals = score(blood_rows, visible)
        np.fmin.at(blood_grid, sh[i], vals)
        i, vals = score(update[~gas[update]], visible)
        sat_best[sh[i]] = vals
        current = np.where(np.isfinite(blood_grid[dest]), blood_grid[dest], sat_best[dest])
        changed = np.isfinite(current) & (current != previous[dest])
        assert ((dest % HOURS) <= now).all()
        np.fmin.at(output[:, now], dest[changed] // HOURS, current[changed])
        previous[dest] = current
    return filled, ratio, output
