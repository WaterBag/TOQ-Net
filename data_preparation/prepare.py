"""Build private, ordered 72-hour tensors from the three study pipelines."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import amsterdam
from . import mimic_mapping as mm
from .targets import HORIZONS, point_targets

FEATURES = amsterdam.ORIG38
SCORES = ["sofa_resp", "sofa_coag", "sofa_liver", "sofa_cv", "sofa_cns", "sofa_renal"]


def mimic_inputs(args):
    f = pd.read_csv(args.features)
    cohort = pd.read_csv(args.cohort, usecols=["stay_id"])
    calcium = mm._extract_calcium(str(args.db_root), cohort, args.chunk_size)
    x = f[["stay_id", "hour", *mm.MAPPED_DYNAMIC]].rename(columns=mm.MAPPED_DYNAMIC)
    x = x.merge(calcium, on=["stay_id","hour"], how="left", validate="one_to_one")
    x["vent"] = x.vent.where(x.vent.isna(), 1.)
    x = x.rename(columns={name[5:]:name for name in FEATURES if name.startswith("orig_")})
    s = pd.read_csv(args.sofa)
    icu = mm._resolve_dir(str(args.db_root), ["mimic_icu","icu"])
    hosp = mm._resolve_dir(str(args.db_root), ["mimic_hosp","hosp","mimic_core"])
    stays = pd.read_csv(mm._resolve_csv(icu,"icustays"),usecols=["stay_id","hadm_id","intime","outtime"])
    adm = pd.read_csv(mm._resolve_csv(hosp,"admissions"),usecols=["hadm_id","deathtime"])
    stays = stays.merge(adm,on="hadm_id",validate="many_to_one").set_index("stay_id")
    end = stays[["outtime","deathtime"]].apply(pd.to_datetime).min(axis=1)
    duration = (end-pd.to_datetime(stays.intime)).dt.total_seconds()/3600
    return x[x.stay_id.isin(cohort.stay_id)],s,duration


def external_inputs(args):
    if args.dataset == "eicu":
        from . import eicu
        _, cohort, f = eicu.build_hourly_dataset(args.db_root,args.work,args.chunk_size)
        s = eicu.calculate_sofa(f,args.work)
        cohort, f, s = eicu.filter_sofa_cohort(cohort, f, s, min_sofa=2)
        duration = cohort.set_index("patientunitstayid").unitdischargeoffset/60
    else:
        cohort,f = amsterdam.build_hourly_dataset(args.db_root,args.work,args.chunk_size,"sepsis3",args.sepsis3)
        s = amsterdam.calculate_sofa(f,args.work)
        c = cohort.set_index("admissionid")
        duration = (c.dischargedat-c.admittedat)/3600000
    return f,s,duration


def write_packet(args, f, s, duration):
    frame = f.loc[f.hour.between(0,71),["stay_id","hour",*FEATURES]].merge(
        s[["stay_id","hour",*SCORES]],on=["stay_id","hour"],validate="one_to_one",how="left")
    frame.sort_values(["stay_id","hour"],inplace=True)
    ids = frame.stay_id.unique()
    if not np.array_equal(frame.hour,np.tile(np.arange(72),len(ids))):
        raise ValueError("Each stay needs exactly 72 hourly bins")
    baseline_features = ["hr", "map", "rr", "gcs", "pao2fio2", "lactate", "wbc", "hemoglobin",
                         "platelet", "bilirubin_total", "creatinine", "bun"]
    first = frame.loc[frame.hour < 24].groupby("stay_id")[baseline_features].first()
    first.to_csv(args.work / "first24.csv", index=False)
    raw = frame[FEATURES].to_numpy(dtype=np.float32).reshape(-1,72,38)
    mask = np.isfinite(raw)
    sofa = frame[SCORES].to_numpy(dtype=np.float32).reshape(-1,72,6)
    followup = duration.loc[ids].to_numpy(dtype=float)
    point_targets(sofa,followup,4)
    indices = {}
    if args.dataset == "mimic":
        order = np.random.default_rng(11).permutation(len(ids))
        n_train, n_val = int(len(ids)*.7), int(len(ids)*.1)
        train,val,test = np.split(order,[n_train,n_train+n_val])
        indices = dict(train=train,val=val,test=test)
        mean,std = np.zeros(38,np.float32),np.ones(38,np.float32)
        in_fu = np.arange(72)[None, :] < np.minimum(followup[train], 72.0)[:, None]
        for i in range(38):
            observed=raw[train,:,i][mask[train,:,i] & in_fu]
            if observed.size:
                mean[i]=observed.mean()
                sd=observed.std()
                std[i]=sd if sd>=1e-5 else 1.
        np.savez(args.work/"mimic_stats.npz",mean=mean,std=std,features=FEATURES)
    else:
        with np.load(args.stats) as z:
            if list(z["features"])!=FEATURES:
                raise ValueError("Feature order differs from training")
            mean,std=z["mean"],z["std"]
    value=np.where(mask,np.clip((raw-mean)/std,-5,5),0).astype(np.float32)
    np.savez(args.output,value=value,mask=mask,sofa=sofa,followup=followup,ids=ids,
             features=FEATURES,dataset=args.dataset,**indices)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=["mimic","eicu","amsterdam"])
    for name in ("db-root","work","output","features","cohort","sofa","stats","sepsis3"):
        p.add_argument("--"+name,type=Path,required=name in ("db-root","work","output"))
    p.add_argument("--chunk-size",type=int,default=1000000)
    a=p.parse_args()
    required={"mimic":["features","cohort","sofa"],"eicu":["stats"],"amsterdam":["stats","sepsis3"]}
    for name in required[a.dataset]:
        if getattr(a,name) is None:p.error("missing --"+name)
    a.work.mkdir(parents=True,exist_ok=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    frames=mimic_inputs(a) if a.dataset=="mimic" else external_inputs(a)
    write_packet(a,*frames)


if __name__=="__main__":
    main()
