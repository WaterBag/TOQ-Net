"""Minute-level eICU treatment evidence and neurologic examinations."""

import numpy as np
import pandas as pd

HOURS = 72
SCALE = 5000  # Separate stays by more than the longest look-back.


def scatter(n, row, hour, values, op="max"):
    arr = np.full((n, HOURS), np.nan, dtype=float)
    row, hour, values = np.asarray(row, int), np.asarray(hour, int), np.asarray(values, float)
    good = (hour >= 0) & (hour < HOURS) & np.isfinite(values)
    index = row[good], hour[good]
    if op == "sum":
        arr[index] = 0
        np.add.at(arr, index, values[good])
    elif op == "mean":
        counts = np.zeros(arr.shape, dtype=int)
        np.add.at(counts, index, 1)
        arr[index] = 0
        np.add.at(arr, index, values[good])
        arr /= np.maximum(counts, 1)
    else:
        reduce = np.fmax if op == "max" else np.fmin
        reduce.at(arr, index, values[good])
    return arr


def ff(x, default):
    return pd.DataFrame(x).ffill(axis=1).fillna(default).to_numpy()


def cv_score(drugs, pressure):
    high = (drugs[:, :, 2] > 0) | (drugs[:, :, 3] > 0)
    low = (drugs[:, :, 0] > 0) | (drugs[:, :, 1] > 0)
    return np.select([high, low, pressure < 70], [3, 2, 1], default=0).astype("int8")


def respiration_score(pf, active):
    return np.select([(pf < 100) & active, (pf < 200) & active, pf < 300, pf < 400],
                     [4, 3, 2, 1], default=0).astype("int8")


def cns_score(gcs):
    numeric = ff(gcs, 15)
    return np.select([numeric < 6, numeric < 10, numeric < 13, numeric < 15],
                     [4, 3, 2, 1], default=0).astype("int8")


def observed_points(n, frame, clock):
    """Resolve minute-level disagreements before taking the hourly maximum."""
    by_t = frame.groupby(["idx", clock], sort=True).state.agg(["min", "max"]).reset_index()
    state = np.where(by_t["min"] != by_t["max"], 2, by_t["min"])
    person, t = by_t.idx.to_numpy(int), by_t[clock].to_numpy(int)
    source = scatter(n, person, t // 60, np.where(state == 2, np.nan, state))
    unclear = np.zeros((n, HOURS), bool)
    unclear[person[state == 2], t[state == 2] // 60] = True
    source[unclear & (source != 1)] = np.nan
    return source, person, t, state


def dose_evidence(n, frame, cutoff):
    """Infer active intervals for scoring and preserve observed cells for the network."""
    frame = frame[(frame.t >= 0) & (frame.t < 4320) & (frame.t < cutoff[frame.idx])]
    source, person, t, state = observed_points(n, frame, "t")
    next_t = pd.Series(t).groupby(person, sort=False).shift(-1).to_numpy(float)
    stop = np.where(np.isfinite(next_t), np.minimum(next_t, t + 360), t + 60)
    stop = np.minimum(stop, np.minimum(4320, cutoff[person])).astype(int)
    retrospective = source.copy()
    active = state == 1
    # An interval starting partway into an hour can touch seven bins.
    for j in range(7):
        hours = t // 60 + j
        supported = active & (hours * 60 < stop) & (hours < HOURS)
        retrospective[person[supported], hours[supported]] = 1
    # Only the first 60 minutes can be known without a later reading.
    x = source.copy()
    end_now = np.minimum(stop, t + 60)
    into_next = active & ((t // 60 + 1) * 60 < end_now)
    p, h = person[into_next], t[into_next] // 60 + 1
    seen = np.isfinite(source[p, h])
    x[p[seen], h[seen]] = 1
    return retrospective, x


def drugs(frame, cutoff):
    rate = pd.to_numeric(frame.drugrate, errors='coerce').astype(float)
    pump = pd.to_numeric(frame.infusionrate, errors='coerce').astype(float)
    conflict = ((rate == 0) & (pump > 0)) | ((rate > 0) & (pump == 0))
    frame['state'] = np.select([~np.isfinite(rate) | (rate < 0) | conflict, rate>0], [2,1], default=0)
    frame['agent'] = np.select([frame.drug.str.contains('norepinephrine|levophed'),
                                frame.drug.str.contains('dobutamine'), frame.drug.str.contains('dopamine')],
                               [3,0,1], default=2)
    raw = np.full((len(cutoff), HOURS, 4), np.nan, dtype=np.float32)
    x = raw.copy()
    for j in range(4):
        raw[:, :, j], x[:, :, j] = dose_evidence(len(cutoff), frame[frame.agent == j], cutoff)
    return raw, x


def point(rows, mask, state, weight=1):
    selected = rows.loc[mask, ['idx', 't', 'available']].copy()
    selected['state'] = state
    selected['rank'] = weight
    return selected


def events(cutoff, care, rt, notes, tx):
    """A tube and positive-pressure support require separate evidence."""
    removed = tx.label.str.contains('endotracheal tube removal', na=False)
    inserted = tx.label.str.contains('endotracheal tube\\|insertion|reintubation', na=False)
    tube = tx.label.str.endswith('endotracheal tube', na=False) | tx.label.str.contains('tube\\|repositioning', na=False)
    invasive = care.airway.isin(['oral ett', 'nasal ett', 'double-lumen tube'])
    trach = care.airway.isin(['tracheostomy', 'cricothyrotomy'])
    ett = (rt.label.isin(['endotracheal tube placement','endotracheal tube moved to']) & rt.val.notna()
           | (rt.label.eq('endotracheal tube placement checked') & rt.val.eq('y'))
           | (rt.label.isin(['secured at-ett','endotracheal position at lip']) &
              (pd.to_numeric(rt.val, errors='coerce') > 0)))
    airway = [
        point(tx, removed, 0, 4), point(tx, inserted, 1, 4), point(tx, tube, 1),
        point(care, invasive, 1, 3), point(care, trach, 2, 3),
        point(care, care.airway.eq('no artificial airway'), 0, 3),
        point(notes, notes.label.str.endswith('/airway/intubated'), 1, 2),
        point(notes, notes.label.str.endswith('/airway/not intubated'), 0, 2),
        point(notes, notes.label.str.endswith('/airway/tracheostomy'), 2, 2),
        point(rt, ett, 1, 3), point(rt, rt.label.isin(['tracheostomy type','trachestomy tube size']), 2, 3),
    ]
    label, val = rt.label, rt.val.fillna('')
    device = label.isin(['o2 device','oxygen delivery method','retired o2 device'])
    mode = label.isin(['ventilator support mode','mechanical ventilator mode'])
    device_on = device & val.isin(['ventilator','mechanical ventilator'])
    mode_on = mode & val.isin(['ac/cmv','cmv','simv','simv+','ps','aprv','apv','spontaneous','cpap'])
    explicitly_not = ((device | mode) & val.str.contains(
        'room air|nasal cannula|hfnc|trach mask|trach collar|venturi|non-rebreather|face mask|simple mask|aerosol mask'))
    niv = ((device & val.isin(['bi-pap','bipap','cpap','s/t'])) |
           (label.eq('non-invasive ventilation mode') & (val != '')) |
           (label.str.startswith('niv setting') & (pd.to_numeric(val, errors='coerce')>0)))
    switch = label.eq('rt vent on/off')
    settings = label.isin(['peep','peep/cpap','vent rate','tidal volume (set)','mean airway pressure',
        'adult con setting set rr','adult con setting set vt','cpap','minute ventilation set(l/min)',
        'ps above peep']) & (pd.to_numeric(val, errors='coerce')>0)
    started = (care.vstart != 0) & (care.vstart <= care.t) & ((care.vend==0) | (care.vend>care.t))
    support = [
        point(tx, removed, 0, 5),
        point(rt, switch & val.isin(['off','suspended','discontinued']), 0, 4),
        point(rt, explicitly_not | niv, 0, 4), point(rt, device_on | mode_on, 1, 3),
        point(rt, switch & val.isin(['continued','on','start']), 1, 2),
        point(rt, settings, 1),
        point(care, started & (invasive | trach), 1, 2),
        point(tx, tx.label.str.contains('mechanical ventilation') & ~tx.label.str.contains('non-invasive'), 1),
        point(tx, tx.label.str.contains('non-invasive ventilation'), 0, 3),
    ]

    def combine(rows):
        df = pd.concat(rows, ignore_index=True)
        df = df[(df.t >= 0) & (df.t < cutoff[df.idx])]
        return df.astype({k:'int32' for k in df.columns})

    return combine(airway), combine(support)


class Timeline:
    """Point evidence through at most six hours, as known at a specified cutoff."""
    def __init__(self, frame):
        x = frame.sort_values(['idx','t','rank','state','available'], ascending=[True,True,True,False,False])
        # Same-priority on/off disagreements resolve to no positive support.
        self.key = x.idx.to_numpy('int64')*SCALE + x.t.to_numpy(int)
        self.ready = x.available.to_numpy(int)
        self.flag = x.state.to_numpy(int)

    def get(self, idx, t, deadline=4320):
        obs = np.asarray(idx, 'int64') * SCALE + np.asarray(t, 'int64')
        if len(self.key) == 0:
            return np.full(len(obs), -1, dtype=int)
        z = np.searchsorted(self.key, obs, side='right') - 1
        limit = np.broadcast_to(deadline, z.shape)
        while True:
            delay = (z>=0) & (obs-self.key[z] < 360) & (self.ready[z] >= limit)
            if not delay.any():
                break
            z[delay] -= 1
        return np.where((z>=0) & (obs-self.key[z] < 360), self.flag[z], -1)


def invasive_at(air, support, idx, t, deadline=4320):
    return (air.get(idx,t,deadline) > 0) & (support.get(idx,t,deadline) == 1)


def ventilation_masks(chart, care, cutoff):
    """Identify respiratory assessments eligible for the study's input masks."""
    label, value = chart.label, chart.val.fillna("")
    positive_setting = label.isin([
        "peep", "peep/cpap", "vent rate", "tidal volume (set)", "mean airway pressure",
        "adult con setting set rr", "adult con setting set vt", "cpap", "niv setting epap",
        "minute ventilation set(l/min)", "niv setting set_rr", "ps above peep",
    ]) & (pd.to_numeric(value, errors="coerce") > 0)
    device = label.isin(["o2 device", "oxygen delivery method", "retired o2 device"])
    mode = label.isin(["non-invasive ventilation mode", "ventilator support mode",
                       "mechanical ventilator mode"])
    positive_mode = (device | mode) & value.isin([
        "ventilator", "mechanical ventilator", "bi-pap", "bipap", "cpap", "s/t",
        "ac/cmv", "cmv", "simv", "simv+", "ps", "aprv", "apv", "spontaneous",
    ])
    negative_mode = (device | mode) & value.str.contains(
        "room air|nasal cannula|hfnc|trach mask|trach collar|venturi|non-rebreather|face mask|simple mask|aerosol mask",
        regex=True, na=False)
    switch = label.eq("rt vent on/off")
    positive = positive_setting | positive_mode | (switch & value.isin(["continued", "start", "on"]))
    negative = negative_mode | (switch & value.isin(["off", "suspended", "discontinued"]))
    points = chart.loc[positive | negative, ["idx", "t", "available"]].copy()
    points["state"] = positive[positive | negative].to_numpy(dtype="int8")
    # The status offset is when the open start is observable. An isolated
    # start or airway device may represent an incomplete historical episode.
    started = (care.vstart != 0) & (care.vstart <= care.t) & (
        (care.vend == 0) | (care.vend > care.t))
    invasive = care.airway.isin(["oral ett", "nasal ett", "double-lumen tube", "cricothyrotomy"])
    active_care = care.loc[started & invasive, ["idx", "t"]].copy()
    active_care["state"] = 1
    active_care["available"] = active_care.t
    rows = pd.concat([points, active_care], ignore_index=True)
    available = rows[rows.available < np.minimum(4320, cutoff[rows.idx])]
    return (np.isfinite(observed_points(len(cutoff), rows, "t")[0]),
            np.isfinite(observed_points(len(cutoff), available, "available")[0]))


def vent_grid(air, support, observations, cutoff, observed_mask, visible):
    when = 'available' if visible else 't'
    rows = observations[(observations[when] < cutoff[observations.idx]) & (observations[when] < 4320)]
    i,t,q = [rows[k].to_numpy(int) for k in ['idx','t',when]]
    deadline = np.minimum((q//60+1)*60,cutoff[i]) if visible else 10**8
    confirmed = invasive_at(air,support,i,t,deadline)
    signal = scatter(len(cutoff),i,q//60,confirmed.astype(float))
    # Column 37 means documented invasive support. A scored zero is only
    # allowed at an observed respiratory assessment. No synthetic observation.
    return np.where(observed_mask, np.nan_to_num(signal,nan=0), np.nan)


def anchor_parts(nurse, notes):
    f = nurse.loc[nurse.label.str.contains("glasgow")].copy()
    f['num'] = pd.to_numeric(f.val, errors='coerce')
    # An intervening exam, including a medication-related inability to score,
    # blocks reuse of an earlier examination, even if that exam lacks a total.
    seen = f[['idx','t','available']].copy()
    f = f[f.num.mod(1)==0]
    anchor = f[f.sublabel.isin(['gcs total','value']) & f.num.between(3,15)].copy()
    cols = ['idx','t','available','num','sublabel']
    parts = f[f.sublabel.isin(['eyes','motor','verbal'])][cols].copy()
    parts['rank'] = 2
    note = notes[notes.label.str.contains(r"/gcs/(?:eyes|motor|verbal) score/[1-6]$")].copy()
    note['sublabel'] = note.label.str.extract(r'/gcs/(eyes|motor|verbal) score/',expand=False)
    note['num'] = pd.to_numeric(note.label.str[-1])
    note['rank'] = 1
    notes_seen = notes.loc[notes.label.str.contains(r"/gcs/(?:score/|[0-9]+$)"), ["idx", "t", "available"]]
    seen = pd.concat([seen,notes_seen],ignore_index=True).groupby(['idx','t'],as_index=False).available.min()
    seen['sublabel'] = 'exam'
    seen['num'] = np.nan
    seen['rank'] = 1
    parts = pd.concat([parts, note[cols+['rank']],seen], ignore_index=True)
    return anchor[cols].copy(), parts


def score_gcs(anchor, parts, airway, cutoff, visible):
    # Each numeric total is an anchor. A later entry cannot retroactively
    # repair an input. Do not borrow a component across a tube-free interval.
    when = 'available' if visible else 't'
    anchor = anchor[(anchor[when] < cutoff[anchor.idx]) & (anchor[when] < 4320)]
    i, t, q = [anchor[k].to_numpy(int) for k in ('idx','t',when)]
    total = anchor.num.to_numpy(float)
    deadline = np.minimum((q//60+1)*60, cutoff[i]) if visible else np.full(len(i), 10**8)
    air = Timeline(airway)
    tube = air.get(i,t,deadline)==1
    direct = total.copy()
    anchors = np.flatnonzero(tube)
    i,t,deadline = i[tube],t[tube],deadline[tube]
    total = total[tube]
    barrier = airway[airway.state!=1].copy()
    barrier['state'] = barrier.t
    boundary = Timeline(barrier).get(i,t,deadline)
    # Only one earlier instant can supply components. A total-only or
    # unassessable intervening exam is still the nearest earlier exam.
    exams = pd.concat([anchor[['idx','t','available']],parts[['idx','t','available']]],
                      ignore_index=True).groupby(['idx','t'],as_index=False).available.min()
    exams['rank'] = 1
    exams['state'] = exams.t
    previous = Timeline(exams).get(i,t-1,deadline)
    scores, ages = {}, {}
    for name, maxval in [('eyes',4),('motor',6),('verbal',5)]:
        sub = parts[(parts.sublabel==name) & parts.num.between(1,maxval)].copy()
        sub['state'] = sub.num
        values = Timeline(sub).get(i,t,deadline)
        sub['state'] = sub.t
        observed = Timeline(sub).get(i,t,deadline)
        usable = ((observed >= 0) & (observed >= boundary)
                  & (air.get(i, np.maximum(observed,0), deadline)==1))
        scores[name] = np.where(usable, values, np.nan)
        ages[name] = t-observed
    em = scores['eyes'] + scores['motor']
    v = scores['verbal']
    same_v = (ages['verbal']==0) & np.isfinite(v) & (total-v >= 2) & (total-v <= 10)
    same_em = (ages['eyes']==0) & (ages['motor']==0) & np.isfinite(em)
    prior_em = (previous>=0) & (t-ages['eyes']==previous) & (t-ages['motor']==previous)
    consistent = (total-em >= 1) & (total-em <= 5) & (same_em | prior_em)
    discord = same_v & same_em & (em+v != total)
    adjusted = np.select([discord, same_v, consistent, total==15],
                         [np.nan, total-v+5, em+5, 15.], default=np.nan)
    assert (adjusted[np.isfinite(adjusted)] <= 15).all()
    direct[anchors] = adjusted
    return scatter(len(cutoff), anchor.idx, q // 60, direct, "min")
