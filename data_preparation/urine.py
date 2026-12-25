"""Net output, collection-time coverage and release-time urine features."""
import numpy as np


def coverage(events, first):
    """Adapt the MIMIC urine-output rate window to admission-relative hours."""
    g = events.groupby(["pos", "t"], sort=True).vol.sum().reset_index()
    pos = g.pos.to_numpy(dtype=int)
    sec = np.rint(g.t.to_numpy() * 3600).astype(np.int64)
    # Separate 72-hour stays by more than the maximum lookback.
    key = 400000 * pos + sec
    left = np.searchsorted(key, key - 23 * 3600, side="left")
    same = (left > 0) & (pos[left - 1] == pos)
    origin = np.minimum(sec[left], np.rint(first[pos] * 3600))
    prior = np.where(same, sec[left - 1], origin)
    span = np.round((sec - prior) / 3600, 2)

    def total(values):
        cumulative = np.r_[0., np.cumsum(values, dtype=np.float64)]
        return cumulative[1:] - cumulative[left]

    net = total(g.vol.to_numpy())
    negative = total(g.vol.lt(0).to_numpy()) > 0
    valid = (span >= 22) & (span <= 30) & (net >= 0) & ~negative
    g["span"] = span
    g["net"] = net
    g["negative_net_record"] = negative
    g["adjusted"] = np.divide(net * 24, span, out=np.full(len(g), np.nan), where=valid)
    return g


def score_grid(windows, n):
    out = np.full((n, 72), np.nan)
    valid = windows.loc[windows.t.ge(23) & windows.adjusted.notna()]
    np.fmax.at(out, (valid.pos.astype(int), np.floor(valid.t).astype(int)), valid.adjusted)
    return out


def realtime(events, n):
    """Rebuild current-bin estimates using only rows released before each cutoff."""
    estimates = np.full((n, 72), np.nan)
    # The derived first heart rate has no release time. Use admission for this stream.
    origin = np.zeros(n)
    for hour in range(24, 73):
        rows = events.loc[(events.available < hour) & (events.t < hour)]
        current = rows.loc[rows.t.ge(hour - 1), "pos"].unique()
        if current.size:
            windows = coverage(rows.loc[rows.pos.isin(current)], origin)
            estimates[:, hour - 1] = score_grid(windows, n)[:, hour - 1]
    return estimates


def urine_arrays(events, followup, first=None):
    """Return retrospective estimates, hourly released volumes and optional LR estimates."""
    n = len(followup)
    end = np.minimum(72, followup)
    d = events.loc[events.t.ge(0) & events.t.lt(end[events.pos]) & events.vol.notna()].copy()
    d["available"] = np.maximum(d.available.astype(float), d.t)
    estimate = score_grid(coverage(d, np.zeros(n) if first is None else first), n)
    released = d.loc[d.available.lt(end[d.pos])]
    hourly = released.groupby(["pos", np.floor(released.available).astype(int)]).vol.sum().reset_index()
    hourly = hourly.loc[hourly.vol.ge(0)]
    available = np.full((n, 72), np.nan, dtype=np.float32)
    available[hourly.pos, hourly.available] = hourly.vol
    trend = realtime(d, n) if first is not None else None
    return estimate, available, trend
