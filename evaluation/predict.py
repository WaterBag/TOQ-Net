"""Export aligned private probabilities from a fixed checkpoint."""
import argparse
import hashlib
from pathlib import Path
import joblib
import numpy as np
from models.sofa_trend import organ_observation_mask, trend_inputs
from data_preparation.targets import point_targets


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("packet","checkpoint","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--split",choices=["val","test","all"],required=True)
    p.add_argument("--device",help="Neural inference device (default: CUDA if available, else CPU)")
    a=p.parse_args()
    lr=a.checkpoint.suffix==".joblib"
    if lr:
        cfg = joblib.load(a.checkpoint)
    else:
        import torch
        from models.network import OrganModel

        a.device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    h=cfg["horizon"]
    with np.load(a.packet) as z:
        ids=z["ids"]; dataset=str(z["dataset"])
        if dataset!="mimic" and a.split!="all":p.error("External cohorts use all stays")
        ix=np.arange(len(ids)) if a.split=="all" else z[a.split]
        y,mask=point_targets(z["sofa"][ix],z["followup"][ix],h)
        m=z["mask"][ix]
        observed,_=organ_observation_mask(m,list(z["features"]))
        if lr:
            xx=trend_inputs(z,h)[ix]
            prob=np.stack([est.predict_proba(xx[:,:,o].reshape(-1,7))[:,1].reshape(mask.shape)
                           for o,est in enumerate(cfg["estimators"])],axis=-1).astype(np.float32)
        else:
            net=OrganModel(cfg["model"],h).to(a.device).eval()
            net.load_state_dict(cfg["state"])
            x=z["value"][ix]
            with torch.no_grad():
                prob=np.concatenate([net(torch.from_numpy(x[i:i+64]).to(a.device),
                        torch.from_numpy(m[i:i+64]).float().to(a.device)).sigmoid().cpu().numpy()
                        for i in range(0,len(ix),64)])
    with a.checkpoint.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez(a.output,target=y,prob=prob,mask=mask,observed=observed[:,h:],
             ids=ids[ix],dataset=dataset,split=a.split,model=cfg["model"],horizon=h,checkpoint_sha256=digest)


if __name__=="__main__":
    main()
