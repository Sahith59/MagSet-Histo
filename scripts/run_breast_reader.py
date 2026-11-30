"""Run a fixed breast-pretrained patch encoder and UNI2-h comparison on one fold."""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from magset.image_hybrid import balanced_folds, linked_groups
from magset.spatial_hybrid import fit_spatial, predict_spatial
from run_breakhis_image_hybrid import LABELS, MANIFEST_SHA256, file_hash, load_cache, original_controls
from run_spatial_hybrid import write_scores


def run(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/"complete.json").exists():
        raise FileExistsError(str(out))
    if file_hash(args.manifest)!=MANIFEST_SHA256:
        raise ValueError("Unregistered inventory")
    rows=pd.read_csv(args.manifest).sort_values("relative_path",ignore_index=True)
    paths=rows.relative_path.to_numpy(dtype=str)
    y=rows.subtype_code.map(LABELS).to_numpy(dtype=int)
    u=load_cache(args.previous/"outputs/cache/uni2.npz",paths)
    b=load_cache(args.cache/"brfound.npz",paths)
    assert u.shape==(7909,1536) and b.shape==(7909,768)
    with np.load(args.cache/"conch_native.npz") as z:
        groups=linked_groups(rows.patient_group_conservative.to_numpy(),z["pixels"])
    with np.load(args.previous/f"outputs/results/split_{args.split}.npz") as z:
        test=z["test_idx"]
    eligible=np.flatnonzero(~np.isin(groups,groups[test]))
    if args.mode=="pilot":
        assert args.split==0
        held=balanced_folds(eligible,groups,y,4)[args.fold]
        fit=np.setdiff1d(eligible,held)
        k=args.fold
    else:
        fit,held,k=eligible,test,args.split
    assert set(groups[fit]).isdisjoint(groups[held])
    arrays=[u[:,None,:],b[:,None,:]]
    scores={}
    diagnostics={}
    for name,inputs in (("breast_joint",arrays),("breast_uni",arrays[:1]),("breast_only",arrays[1:])):
        model=fit_spatial([x[fit] for x in inputs],y[fit],groups[fit],mode="single")
        xe=[x[held] for x in inputs]
        pm,ps=predict_spatial(model,xe)
        destination=out/f"{name}.joblib"
        joblib.dump(model,destination,compress=1)
        rpm,rps=predict_spatial(joblib.load(destination),xe)
        np.testing.assert_array_equal(rpm,pm)
        np.testing.assert_array_equal(rps,ps)
        scores[name]=(pm,ps,np.full(len(held),0.5))
        diagnostics[name]={"sha256":file_hash(destination),**{s:model[s]["fit"] for s in ("gate","subtype")}}
    if args.mode=="outer":
        c=load_cache(args.previous/"outputs/cache/conch.npz",paths)
        scores.update(original_controls(args.previous,rows,u,c,groups,y,fit,held,k,out))
    data={"idx":held,"fold":np.full(len(held),k),"y5":y[held]}
    for name,values in scores.items():
        data.update({name+"__"+key:value for key,value in zip(("pm","ps","theta"),values)})
    np.savez_compressed(out/"predictions.npz",**data)
    write_scores(out,data)
    (out/"roles.json").write_text(json.dumps([{"fold":k,"split":args.split,"train_idx":fit.tolist(),"eval_idx":held.tolist()}]))
    (out/"models.json").write_text(json.dumps(diagnostics))
    (out/"complete.json").write_text(json.dumps({"job":os.getenv("SLURM_JOB_ID"),"device":torch.cuda.get_device_name(0),
        "runner_sha256":file_hash(Path(__file__)),"features_sha256":file_hash(args.cache/"brfound.npz"),
        "model_sha256":file_hash(Path(__file__).resolve().parents[1]/"magset/spatial_hybrid.py"),
        "predictions_sha256":file_hash(out/"predictions.npz")}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["pilot","outer"])
    p.add_argument("--split",type=int,choices=range(10),default=0)
    p.add_argument("--fold",type=int,choices=range(4),default=0)
    for name in ("previous","cache","manifest","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
