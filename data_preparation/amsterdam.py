"""AmsterdamUMCdb measurement and registration streams on the ICU admission clock."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import ORIG38

MS_PER_HOUR = 60 * 60 * 1000
H = MS_PER_HOUR

FEATURE_MAP: dict[int, list[str]] = {
    6640: ["hr"], 13075: ["hr"],
    6641: ["sbp"], 6678: ["sbp"], 8841: ["sbp"],
    6643: ["dbp"], 6680: ["dbp"], 8842: ["dbp"],
    6642: ["map"], 6679: ["map"], 8843: ["map"], 13093: ["map"], 14454: ["map"], 16612: ["map"],
    8873: ["rr"], 12266: ["rr"], 8874: ["rr"], 13092: ["rr"], 14455: ["rr"], 16613: ["rr"],
    6709: ["spo2"],
    8658: ["temp"], 8659: ["temp"], 8662: ["temp"], 13058: ["temp"], 13059: ["temp"],
    13060: ["temp"], 13061: ["temp"], 13062: ["temp"], 13063: ["temp"], 13952: ["temp"], 16110: ["temp"],
    6848: ["ph"], 12310: ["ph"], 13080: ["ph"], 14467: ["ph"], 16625: ["ph"],
    7433: ["po2"], 9996: ["po2"], 21214: ["po2"],
    6846: ["pco2"], 9990: ["pco2"], 21213: ["pco2"],
    10053: ["lactate"],
    6779: ["wbc"], 9965: ["wbc"], 13073: ["wbc"], 14475: ["wbc"], 16633: ["wbc"],
    6778: ["hemoglobin"], 9960: ["hemoglobin"], 10286: ["hemoglobin"],
    6777: ["hematocrit"], 11423: ["hematocrit"], 11545: ["hematocrit"], 13074: ["hematocrit"], 14473: ["hematocrit"], 16631: ["hematocrit"],
    6797: ["platelet"], 9964: ["platelet"], 10409: ["platelet"], 14252: ["platelet"],
    6850: ["bun"], 9943: ["bun"],
    6836: ["creatinine"], 9941: ["creatinine"], 13069: ["creatinine"], 14479: ["creatinine"], 16637: ["creatinine"],
    6840: ["sodium"], 9924: ["sodium"], 13068: ["sodium"], 14480: ["sodium"], 16638: ["sodium"],
    6835: ["potassium"], 9927: ["potassium"], 13070: ["potassium"], 14478: ["potassium"], 16636: ["potassium"],
    6819: ["chloride"], 9930: ["chloride"],
    6817: ["calcium"], 9933: ["calcium"],
    9559: ["aniongap"],
    6810: ["bicarbonate"], 9992: ["bicarbonate"],
    6833: ["glucose"], 9947: ["glucose"], 9557: ["glucose"],
    6789: ["inr"], 11893: ["inr"], 11894: ["inr"],
    11944: ["ptt"], 17982: ["ptt"],
    6800: ["alt"], 11978: ["alt"],
    6806: ["ast"], 11990: ["ast"],
    9945: ["bilirubin_total"], 6813: ["bilirubin_total"],
    8794: ["orig_urineoutput"], 8796: ["orig_urineoutput"], 8798: ["orig_urineoutput"],
    8800: ["orig_urineoutput"], 8803: ["orig_urineoutput"], 10743: ["orig_urineoutput"], 10745: ["orig_urineoutput"],
    19921: ["orig_urineoutput"], 19922: ["orig_urineoutput"],
    6699: ["fio2"], 16246: ["fio2"],
}

AGG = {
    **{k: "mean" for k in ["sodium", "potassium", "chloride", "pco2"]},
    **{k: "min" for k in ["sbp", "dbp", "map", "spo2", "po2", "ph", "pao2fio2", "platelet", "hemoglobin", "hematocrit", "bicarbonate", "gcs"]},
    **{k: "max" for k in ["hr", "rr", "temp", "lactate", "creatinine", "bun", "bilirubin_total", "alt", "ast", "wbc", "pt", "ptt", "inr", "glucose", "aniongap", "calcium", "fio2", "orig_dobutamine", "orig_dopamine", "orig_epinephrine", "orig_norepinephrine", "orig_vent"]},
    "orig_urineoutput": "sum",
}

RANGE_LIMITS = {
    "hr": (0, 300), "sbp": (1, 400), "dbp": (1, 300), "map": (1, 300), "rr": (0, 100),
    "spo2": (0, 100), "temp": (20, 45), "fio2": (21, 100), "po2": (0, 1000), "pco2": (0, 500),
    "ph": (6.5, 8.5), "sodium": (100, 180), "potassium": (0, 15), "chloride": (50, 150),
    "bicarbonate": (0, 60), "glucose": (0, 2000), "creatinine": (0, 20), "bun": (0, 200),
    "lactate": (0, 30), "bilirubin_total": (0, 60), "aniongap": (0, 100), "calcium": (0, 20),
    "alt": (0, 5000), "ast": (0, 5000), "wbc": (0, 200), "platelet": (0, 2000),
    "hemoglobin": (0, 30), "hematocrit": (0, 100), "pt": (0, 200), "ptt": (0, 200), "inr": (0, 20),
    "orig_urineoutput": (0, np.inf),
}

GCS_COMPONENT_ITEMS = {
    6732: ("eye", lambda valueid: 5 - valueid),
    13077: ("eye", lambda valueid: valueid),
    14470: ("eye", lambda valueid: valueid - 4),
    16628: ("eye", lambda valueid: valueid - 4),
    19635: ("eye", lambda valueid: valueid - 4),
    19638: ("eye", lambda valueid: valueid - 8),
    6734: ("motor", lambda valueid: 7 - valueid),
    13072: ("motor", lambda valueid: valueid),
    14476: ("motor", lambda valueid: valueid - 6),
    16634: ("motor", lambda valueid: valueid - 6),
    19636: ("motor", lambda valueid: valueid - 6),
    19639: ("motor", lambda valueid: valueid - 12),
    6735: ("verbal", lambda valueid: max(1, 6 - valueid) if valueid != 8 else 1),
    13066: ("verbal", lambda valueid: max(1, valueid)),
    14482: ("verbal", lambda valueid: max(1, valueid - 5)),
    16640: ("verbal", lambda valueid: max(1, valueid - 5)),
    19637: ("verbal", lambda valueid: max(1, valueid - 9)),
    19640: ("verbal", lambda valueid: max(1, valueid - 15)),
}

DRUG_FEATURES = {
    7178: "orig_dobutamine",
    7179: "orig_dopamine",
    6818: "orig_epinephrine",
    7229: "orig_norepinephrine",
}

O2_FLOW_ITEMIDS = {8845, 10387, 18587}
FIO2_SUPPORT_ITEMIDS = {6699, 12279, 12282, 12329, 12369, 16246, 20134, 20656}
PO2_ITEMIDS = {7433, 9996, 21214}
O2_DEVICE_ITEMID = 8189
SPECIMEN_SOURCE_ITEMID = 11646

URINE = tuple(item for item, names in FEATURE_MAP.items() if names == ["orig_urineoutput"])
VENT = (9328, 10740, 9671, 12634, 12635)


def parse_midpoint(text: object) -> float:
    if pd.isna(text):
        return np.nan
    s = str(text)
    if s.endswith("+"):
        return float(s[:-1])
    if "-" in s:
        left, right = s.split("-", 1)
        return (float(left) + float(right)) / 2.0
    return np.nan


def convert_value(feature: str, itemid: int, unitid: int, value: pd.Series) -> pd.Series:
    out = pd.to_numeric(value, errors="coerce").astype("float64")
    if feature in {"po2", "pco2"} and int(itemid) in {21213, 21214}:
        out = out * 7.50061683
    if feature == "hemoglobin":
        out = out * 1.6114
    if feature == "hematocrit":
        out = np.where(out <= 1.0, out * 100.0, out)
    if feature == "bun":
        out = out * 2.801
    if feature == "creatinine":
        out = out / 88.4
    if feature == "calcium":
        out = out * 4.0
    if feature == "glucose":
        out = out * 18.0182
    if feature == "bilirubin_total":
        out = out / 17.104
    if feature == "fio2":
        out = np.where(out <= 1.0, out * 100.0, out)
    return pd.Series(out, index=value.index)


def build_cohort(root: Path, sepsis3: Path) -> pd.DataFrame:
    admissions = pd.read_csv(root / "admissions.csv", encoding="latin1")
    episodes = pd.read_csv(sepsis3, usecols=["admissionid", "sepsis_episode"],
                           dtype={"sepsis_episode": "boolean"})
    eligible = episodes.loc[episodes.sepsis_episode, "admissionid"]
    # Use recorded integer length of stay for entry, exact elapsed hours for follow-up.
    selected = admissions.loc[
        admissions.location.str.contains("IC", na=False)
        & admissions.agegroup.map(parse_midpoint).ge(18)
        & admissions.lengthofstay.ge(48)
        & admissions.admissionid.isin(eligible)
    ]
    if selected.empty:
        raise ValueError("Amsterdam external cohort is empty.")
    first = selected.sort_values(["patientid", "admittedat", "admissionid"]).drop_duplicates("patientid")
    cohort = first[["admissionid", "admittedat", "dischargedat"]].sort_values("admissionid").copy()
    cohort["pos"] = np.arange(len(cohort), dtype=np.int32)
    return cohort


def chart_rows(path, cohort, items, field, chunk_size):
    offsets = cohort.set_index("admissionid").admittedat
    columns = ["admissionid", "measuredat", "registeredat", "itemid", field]
    rows = []
    for frame in pd.read_csv(path, encoding="latin1", usecols=columns, chunksize=chunk_size):
        frame = frame.loc[frame.admissionid.isin(offsets.index) & frame.itemid.isin(items)].copy()
        for col in ("measuredat", "registeredat"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce") - frame.admissionid.map(offsets)
        rows.append(frame.loc[frame.measuredat.between(-H // 2, 72 * H - 1)])
    return pd.concat(rows, ignore_index=True)


def input_table(path):
    # DuckDB's SQL reader supports the legacy Latin-1 export.
    filename = path.as_posix().replace("'", "''")
    return f"""read_csv('{filename}', header=true, delim=',', encoding='latin-1',
                        all_varchar=true, strict_mode=false, ignore_errors=true)"""


def sources(con, root, cohort, chunk_size):
    con.register("cohort", cohort)
    con.register("chart", chart_rows(root / "listitems.csv", cohort, set(GCS_COMPONENT_ITEMS)
                                     | {O2_DEVICE_ITEMID}, "valueid", chunk_size))
    con.register("specimen", chart_rows(root / "freetextitems.csv", cohort, {SPECIMEN_SOURCE_ITEMID},
                                        "value", chunk_size))
    # Include half an hour of pre-admission oxygen measurements.
    items = tuple(sorted(set(FEATURE_MAP) | O2_FLOW_ITEMIDS | FIO2_SUPPORT_ITEMIDS))
    con.execute(f"""
        CREATE TEMP TABLE num AS
        WITH measured AS (
            SELECT pos, try_cast(itemid AS INTEGER) AS itemid,
                   try_cast(value AS DOUBLE) AS val_num, try_cast(unitid AS INTEGER) AS unitid,
                   try_cast(measuredat AS BIGINT) - admittedat AS tm,
                   try_cast(registeredat AS BIGINT) - admittedat AS registered_ms,
                   try_cast(updatedat AS BIGINT) - admittedat AS updated_ms
            FROM {input_table(root / "numericitems.csv")} n JOIN cohort c ON try_cast(n.admissionid AS BIGINT) = c.admissionid
            WHERE try_cast(itemid AS INTEGER) IN {items}
        )
        SELECT pos, itemid, val_num, unitid, tm,
               CASE WHEN registered_ms IS NOT NULL OR updated_ms IS NOT NULL
                    THEN greatest(tm, coalesce(registered_ms, updated_ms)) END AS av
        FROM measured WHERE tm >= {-H // 2} AND tm < {72 * H} AND val_num IS NOT NULL
    """)
    con.execute("""
        CREATE TEMP VIEW blood AS
        SELECT pos, measuredat::BIGINT AS tm, value::VARCHAR AS source, registeredat::BIGINT AS stamp
        FROM specimen JOIN cohort USING (admissionid)
    """)
    urine = con.execute(f"""
        SELECT pos, tm/{H}.0 AS t, av/{H}.0 AS available, val_num AS vol
        FROM num WHERE itemid IN {URINE} AND tm >= 0 AND val_num >= 0 AND unitid = 6
        ORDER BY pos, t, available, vol
    """).df()
    process = con.execute(f"""
        SELECT pos, n.itemid::INTEGER AS itemid, n.start::BIGINT - admittedat AS a,
               n.stop::BIGINT - admittedat AS b
        FROM {input_table(root / "processitems.csv")} n JOIN cohort c ON n.admissionid::BIGINT = c.admissionid
        WHERE n.itemid::INTEGER IN {VENT} AND a < {72 * H} AND b >= 0 AND b > a
    """).df()
    drugs = con.execute(f"""
        SELECT pos, n.itemid::INTEGER AS itemid, n.start::BIGINT - admittedat AS a,
               n.stop::BIGINT - admittedat AS b, rate::DOUBLE AS rate, rateunit,
               ordercategoryid::INTEGER AS cat, action
        FROM {input_table(root / "drugitems.csv")} n JOIN cohort c ON n.admissionid::BIGINT = c.admissionid
        WHERE n.itemid::INTEGER IN {tuple(DRUG_FEATURES)} AND a < {72 * H} AND b >= 0
    """).df()
    return urine, process, drugs


def grid(n, frame, column, how):
    values = frame.groupby(["pos", "hour"], sort=False)[column].agg(how)
    out = np.full((n, 72), np.nan)
    i, j = values.index.get_level_values(0), values.index.get_level_values(1)
    keep = (j >= 0) & (j < 72)
    out[i[keep].astype(int), j[keep].astype(int)] = values.to_numpy()[keep]
    return out


def numeric_features(con, raw, x):
    for feature in sorted({names[0] for names in FEATURE_MAP.values()} - {"fio2", "orig_urineoutput"}):
        items = tuple(i for i, names in FEATURE_MAP.items() if feature in names)
        if feature == "po2":
            select = "CASE WHEN num.av IS NOT NULL THEN greatest(num.av, stamp) END AS av"
            join = "LEFT JOIN blood USING (pos, tm)"
            condition = "AND (source IS NULL OR lower(source) LIKE '%art%')"
        else:
            select, join, condition = "av", "", ""
        events = con.execute(f"""
            SELECT pos, itemid, tm, {select}, val_num
            FROM num {join}
            WHERE itemid IN {items} AND tm >= 0 {condition}
        """).df()
        if events.empty:
            continue
        for item, group in events.groupby("itemid"):
            events.loc[group.index, "val_num"] = convert_value(feature, item, 0, group.val_num)
        events = events.loc[events.val_num.between(*RANGE_LIMITS[feature])].copy()
        index = ORIG38.index(feature)
        # The common packet builder substitutes the measurement-hour platelet channel.
        for clock, tensor in (("tm", raw), ("av", x)):
            events["hour"] = events[clock] // H
            tensor[:, :, index] = grid(len(raw), events, "val_num", AGG[feature])


def forward(values, default):
    return pd.DataFrame(values).ffill(axis=1).fillna(default).to_numpy()


def interval_endpoint(intervals, n):
    """Endpoint t is exposed exactly when start < t <= stop."""
    start = np.clip(intervals.a.to_numpy(dtype=np.int64) // H, 0, 72)
    stop = np.clip(intervals.b.to_numpy(dtype=np.int64) // H, 0, 72)
    delta = np.zeros((n, 73), np.int32)
    np.add.at(delta, (intervals.pos, start), 1)
    np.add.at(delta, (intervals.pos, stop), -1)
    return delta[:, :72].cumsum(1) > 0


def airway_at(intervals, pos, tm):
    """Return [start, stop) membership and segment for actual sample times.

    A segment changes even after a brief intervening extubation and restart.
    Overlapping or touching records form the same episode.
    """
    rows = intervals.sort_values(["pos", "a", "b"]).copy()
    rows["end"] = rows.groupby("pos").b.cummax()
    previous = rows.groupby("pos").end.shift()
    new = previous.isna() | (rows.a > previous)
    episodes = rows.groupby(new.cumsum(), sort=False).agg(pos=("pos", "first"), a=("a", "min"), b=("b", "max"))
    # Give each stay a disjoint time range for a single sorted lookup.
    clock = (np.asarray(pos, dtype=np.int64) + 1) * 80 * H + np.asarray(tm, dtype=np.int64)
    ref = (episodes.pos.to_numpy(dtype=np.int64) + 1) * 80 * H
    starts = ref + np.clip(episodes.a.to_numpy(), -H, 72 * H)
    stops = ref + np.clip(episodes.b.to_numpy(), -H, 72 * H)
    assert ((np.asarray(tm) >= 0) & (np.asarray(tm) < 72 * H)).all()
    entered = np.searchsorted(starts, clock, side="right")
    left = np.searchsorted(stops, clock, side="right")
    return entered > left, entered + left


def drug_rule(drugs):
    return drugs.loc[drugs.cat.eq(65) & drugs.rate.gt(0.1) & ~drugs.action.eq("Flush")
                     & (drugs.b > drugs.a)]


def cardiovascular(drugs, raw, x):
    active = drug_rule(drugs)
    if not active.rateunit.eq("ml/uur").all():
        raise ValueError("Expected Amsterdam infusion rates in mL/h (ml/uur)")
    for item, feature in DRUG_FEATURES.items():
        on = interval_endpoint(active.loc[active.itemid == item], len(raw))
        j = ORIG38.index(feature)
        raw[:, :, j] = x[:, :, j] = np.where(on, 1., np.nan)
    pressure = forward(raw[:, :, 3], 80)
    high = (raw[:, :, 34:36] > 0).any(axis=2)
    low = (raw[:, :, 32:34] > 0).any(axis=2)
    return np.select([high, low, pressure < 70], [3, 2, 1], default=0).astype(np.int8)


def gcs_events(con, process):
    events = con.execute(f"""
        SELECT pos,itemid,valueid,measuredat::BIGINT AS tm,
               greatest(measuredat,registeredat)::BIGINT AS av
        FROM chart JOIN cohort USING (admissionid)
        WHERE itemid IN {tuple(GCS_COMPONENT_ITEMS)} AND measuredat>=0
        """).df()
    if events.empty:
        return events
    pieces = []
    for k, rows in events.groupby("itemid"):
        comp, convert = GCS_COMPONENT_ITEMS[k]
        p = rows[["pos", "tm", "av"]].copy()
        p["comp"] = comp
        p["score"] = rows.valueid.map(convert)
        p["tube_chart"] = rows.valueid.eq({6735: 8, 19637: 9, 19640: 15}.get(k, -1))
        pieces.append(p)
    parts = pd.concat(pieces, ignore_index=True)
    airway = process[process.itemid.isin([9328, 12634, 12635])]
    parts["airway"], parts["episode"] = airway_at(airway, parts.pos, parts.tm)
    assert parts.av.notna().all() and (parts.av >= parts.tm).all()
    return parts


def assessments(con, parts, clock):
    assert clock in ("av", "tm")
    con.register("parts", parts)
    # Each new GCS component can anchor an assessment. A previous component is
    # eligible only at the immediately preceding assessment, <6 h old,
    # and from the same airway state. Do not chain imputed components.
    return con.execute(f"""
        WITH anchors AS (
          SELECT DISTINCT pos,tm,episode,{clock}//{H} AS h
          FROM parts WHERE {clock} < {72*H}
        ), known AS (
          SELECT a.pos,a.tm,a.h,p.tm AS recorded,
              bool_or(p.airway OR p.tube_chart) AS intub,
              max(p.score) FILTER (WHERE comp='eye') AS e,
              max(p.score) FILTER (WHERE comp='motor') AS m,
              max(p.score) FILTER (WHERE comp='verbal') AS v
          FROM anchors a JOIN parts p ON p.pos=a.pos AND p.episode=a.episode
             AND p.tm<=a.tm AND p.tm>a.tm-{6*H} AND p.{clock}<(a.h+1)*{H}
          GROUP BY 1,2,3,4
        ), tagged AS (
          SELECT *,bool_or(intub AND recorded=tm) OVER (PARTITION BY pos,tm,h) AS intub_now,
                 row_number() OVER (PARTITION BY pos,tm,h ORDER BY recorded DESC) AS distance_rank
          FROM known
        ), components AS (
          SELECT pos,tm,h AS hour,intub_now,
               arg_max(e,recorded) AS eye,arg_max(m,recorded) AS motor,
               CASE WHEN intub_now THEN 5 ELSE arg_max(v,recorded) END AS verbal,
               bool_or(recorded=tm AND e IS NOT NULL AND m IS NOT NULL
                       AND (intub_now OR v IS NOT NULL)) AS complete_at_anchor
          FROM tagged WHERE intub=intub_now AND distance_rank<=2 GROUP BY 1,2,3,4
        )
        SELECT *,eye+motor+verbal AS gcs FROM components
    """).df()


def gcs(con, process, raw, x):
    parts = gcs_events(con, process)
    if not parts.empty:
        for clock, tensor in (("tm", raw), ("av", x)):
            ready = assessments(con, parts, clock).dropna(subset=["gcs"])
            if not ready.gcs.between(3, 15).all():
                raise ValueError("Amsterdam GCS outside 3 to 15")
            tensor[:, :, 7] = grid(len(raw), ready, "gcs", "min")
    scores = forward(raw[:, :, 7], 15)
    return np.select([scores < 6, scores < 10, scores < 13, scores < 15],
                     [4, 3, 2, 1], default=0).astype(np.int8)


def estimate_fio2_fraction(table: pd.DataFrame) -> pd.DataFrame:
    df = table.copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["valueid"] = pd.to_numeric(df["valueid"], errors="coerce")
    df["ventilatory_support"] = df["itemid"].isin(FIO2_SUPPORT_ITEMIDS)
    df["fio2"] = 0.21

    support = df["ventilatory_support"] & df["value"].notna()
    support_value = df.loc[support, "value"].astype(float)
    df.loc[support, "fio2"] = np.where(support_value > 1.0, support_value / 100.0, support_value)

    no_support = ~df["ventilatory_support"]
    nasal = df["valueid"].isin([2, 7])
    mask_low = df["valueid"].isin([1, 3, 4, 8, 9, 18, 19])
    mask_high = df["valueid"].isin([10, 11, 13, 14, 15, 16, 17])
    room_air = df["valueid"].isin([12])
    flow = df["value"]

    ind = no_support & nasal
    df.loc[ind & (flow >= 1) & (flow < 2), "fio2"] = 0.22
    df.loc[ind & (flow >= 2) & (flow < 3), "fio2"] = 0.25
    df.loc[ind & (flow >= 3) & (flow < 4), "fio2"] = 0.27
    df.loc[ind & (flow >= 4) & (flow < 5), "fio2"] = 0.30
    df.loc[ind & (flow >= 5), "fio2"] = 0.35

    ind = no_support & mask_low
    df.loc[ind & (flow >= 1) & (flow < 2), "fio2"] = 0.22
    df.loc[ind & (flow >= 2) & (flow < 3), "fio2"] = 0.25
    df.loc[ind & (flow >= 3) & (flow < 4), "fio2"] = 0.27
    df.loc[ind & (flow >= 4) & (flow < 5), "fio2"] = 0.30
    df.loc[ind & (flow >= 5) & (flow < 6), "fio2"] = 0.35
    df.loc[ind & (flow >= 6) & (flow < 7), "fio2"] = 0.40
    df.loc[ind & (flow >= 7) & (flow < 8), "fio2"] = 0.45
    df.loc[ind & (flow >= 8), "fio2"] = 0.50

    ind = no_support & mask_high
    df.loc[ind & (flow >= 6) & (flow < 7), "fio2"] = 0.60
    df.loc[ind & (flow >= 7) & (flow < 8), "fio2"] = 0.70
    df.loc[ind & (flow >= 8) & (flow < 9), "fio2"] = 0.80
    df.loc[ind & (flow >= 9) & (flow < 10), "fio2"] = 0.85
    df.loc[ind & (flow >= 10), "fio2"] = 0.90
    df.loc[no_support & room_air, "fio2"] = 0.21

    df.loc[(df["fio2"] < 0.20) | (df["fio2"] > 1.0), "fio2"] = np.nan
    return df.dropna(subset=["fio2"])


def oxygen_sources(con):
    support_ids = tuple(sorted(FIO2_SUPPORT_ITEMIDS - {20656}))
    devices = con.execute(f"""
        SELECT pos, measuredat::BIGINT AS tm, valueid, registeredat::BIGINT AS device_entered
        FROM chart JOIN cohort USING (admissionid)
        WHERE itemid = {O2_DEVICE_ITEMID}
    """).df()
    flow = con.execute(f"""
        SELECT pos, tm, av, itemid, val_num AS value
        FROM num WHERE itemid IN {tuple(O2_FLOW_ITEMIDS)} AND val_num > 0
    """).df()
    flow = estimate_fio2_fraction(flow.merge(devices, on=["pos", "tm"], how="left"))
    flow["av"] = np.fmax(flow.av.to_numpy(dtype=float, na_value=np.nan),
                         flow.device_entered.to_numpy(dtype=float, na_value=np.nan))
    flow = flow.dropna(subset=["av"])
    flow["av"] = flow.av.astype(np.int64)
    con.register("estimated", flow[["pos", "tm", "av", "fio2", "itemid"]])
    con.execute(f"""
        CREATE TEMP TABLE fi AS
        SELECT pos, tm, av, itemid, fio2,
            CASE WHEN itemid=12279 THEN 0 WHEN itemid=12282 THEN 1 ELSE 2 END AS priority
        FROM (SELECT pos, tm, av, itemid, IF(val_num > 1, val_num / 100, val_num) AS fio2
              FROM num WHERE itemid IN {support_ids} AND val_num > 0)
        WHERE fio2 BETWEEN 0.20 AND 1 AND av IS NOT NULL
        UNION ALL SELECT pos, tm, av, itemid, fio2, 3 FROM estimated
    """)
    con.execute(f"""
        CREATE TEMP TABLE pa AS
        WITH gases AS (
          SELECT pos, tm, greatest(av, stamp) AS av,
                 IF(unitid = 152, val_num * 7.50061683, val_num) AS po2
          FROM num LEFT JOIN blood USING (pos, tm)
          WHERE itemid IN {tuple(PO2_ITEMIDS)} AND tm >= 0 AND num.av IS NOT NULL
            AND (source IS NULL OR lower(source) LIKE '%art%')
        ) SELECT row_number() OVER () AS gas, pos, tm, av, po2
          FROM gases WHERE po2 >= 50
    """)


def pairs(con, online, limit=72):
    # For inputs, select the first hour with a visible pair. Within that hour
    # choose the nearest FiO2 at or before the gas, then apply source priority.
    order = "ready_hour, " if online else ""
    cutoff = f"AND f.av<{limit*H} AND p.av<{limit*H}" if online else ""
    return con.execute(f"""
        WITH candidates AS (
          SELECT p.gas,p.pos,p.tm,f.tm AS ft,p.av AS gas_av,f.av AS fi_av,
                 greatest(p.av,f.av)::BIGINT//{H} AS ready_hour,
                 p.po2/f.fio2 AS pf,f.priority,f.fio2,f.itemid
          FROM (SELECT * FROM pa WHERE tm<{limit*H}) p
          JOIN fi f ON p.pos=f.pos AND f.tm BETWEEN p.tm-{H} AND p.tm {cutoff}
        )
        SELECT gas,pos,tm,ft,gas_av,fi_av,ready_hour,least(1000.0,pf) AS pf
        FROM candidates
        QUALIFY row_number() OVER (
            PARTITION BY gas ORDER BY {order}ft DESC,priority,fio2 DESC,itemid,fi_av
        )=1""").df()


def respiratory(con, process, raw, x):
    oxygen_sources(con)
    invasive = process.loc[process.itemid == 9328]
    support = interval_endpoint(invasive, len(raw))
    raw[:, :, 37] = x[:, :, 37] = np.where(support, 1., np.nan)
    clinical = pairs(con, False)
    visible = pairs(con, True)
    clinical["hour"] = clinical.tm // H
    visible["hour"] = visible.ready_hour
    # Grade each gas using support at that sample time before taking the worst grade.
    active, _ = airway_at(invasive, clinical.pos, clinical.tm)
    pf = clinical.pf
    clinical["grade"] = np.select([(pf < 100) & active, (pf < 200) & active, pf < 300, pf < 400],
                                  [4, 3, 2, 1], default=0)
    raw[:, :, 11] = grid(len(raw), clinical, "pf", "min")
    x[:, :, 11] = grid(len(raw), visible, "pf", "min")
    return forward(grid(len(raw), clinical, "grade", "max"), 0).astype(np.int8)


def extract(args):
    """Return both clocks and the event-level urine table for shared packet construction."""
    root = args.db_root / "data"
    cohort = build_cohort(root, args.sepsis3)
    ids = cohort.admissionid.to_numpy()
    fu = ((cohort.dischargedat - cohort.admittedat) / H).to_numpy()
    raw = np.full((len(ids), 72, len(ORIG38)), np.nan, dtype=np.float32)
    x = np.full_like(raw, np.nan)
    with duckdb.connect(config={"threads": 2, "memory_limit": "3GB",
                                "temp_directory": str(args.work / "tmp"),
                                "preserve_insertion_order": False}) as con:
        urine, process, drugs = sources(con, root, cohort, args.chunk_size)
        numeric_features(con, raw, x)
        cv = cardiovascular(drugs, raw, x)
        cns = gcs(con, process, raw, x)
        resp = respiratory(con, process, raw, x)
    incomplete = np.arange(1, 73) > fu[:, None]
    raw[incomplete] = x[incomplete] = np.nan
    return dict(ids=ids, fu=fu, raw=raw, x=x, resp=resp, cv=cv, cns=cns, urine=urine)
