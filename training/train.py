"""Fit the MIMIC development model, selecting on validation macro AUPRC."""
import argparse
from pathlib import Path
import joblib
import numpy as np
from data_preparation.targets import HORIZONS, point_targets
from models import PARAMETERS
from models.sofa_trend import trend_inputs, train_logistic_models


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packet",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",choices=[*PARAMETERS,"sofa_lr"],default="toq")
    p.add_argument("--horizon",type=int,choices=HORIZONS,default=4)
    p.add_argument("--device",help="Neural training device (default: CUDA if available, else CPU)")
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with np.load(a.packet) as z:
        if str(z["dataset"])!="mimic": raise ValueError("Fit on MIMIC only")
        targets,valid=point_targets(z["sofa"],z["followup"],a.horizon)
        splits={k:z[k] for k in ("train","val","test")}
        if a.model=="sofa_lr":
            if a.output.suffix != ".joblib":
                p.error("Use a .joblib output for sofa_lr so prediction can identify the checkpoint")
            fitted,_,_=train_logistic_models(trend_inputs(z,a.horizon),targets,valid,splits,[.01,.1,1,10])
            joblib.dump(dict(model=a.model,horizon=a.horizon,estimators=fitted),a.output)
            return
        import torch
        from models.network import OrganModel
        from .objective import _fd_loss, _binary_auprc

        a.device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        x=torch.from_numpy(z["value"]); m=torch.from_numpy(z["mask"]).float()
    y=torch.from_numpy(targets); valid=torch.from_numpy(valid)
    train=torch.from_numpy(splits["train"]); val=torch.from_numpy(splits["val"])
    torch.manual_seed(101)
    net=OrganModel(a.model,a.horizon).to(a.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=0)
    best=-1.; best_epoch=0
    for epoch in range(1,81):
        net.train()
        for ix in train[torch.randperm(len(train))].split(32):
            opt.zero_grad()
            pred=net(x[ix].to(a.device),m[ix].to(a.device))
            loss=_fd_loss(pred,y[ix].to(a.device),valid[ix].to(a.device),pred.new_ones(6))
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            prob=torch.cat([net(x[ix].to(a.device),m[ix].to(a.device)).sigmoid().cpu() for ix in val.split(64)])
        yt=y[val][valid[val]]; pp=prob[valid[val]]
        aps=[_binary_auprc(yt[:,o],pp[:,o]) for o in range(6)]
        score=float(np.nanmean(aps))
        print(f"epoch {epoch}: validation macro AP {score:.6f}",flush=True)
        if score>best:
            best,best_epoch=score,epoch
            torch.save(dict(model=a.model,horizon=a.horizon,state=net.state_dict(),
                            epoch=epoch,validation_ap=score),a.output)
        if epoch-best_epoch>=7:break
    if not best_epoch: raise RuntimeError("No valid checkpoint selected")


if __name__=="__main__":
    main()
