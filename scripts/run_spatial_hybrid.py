"""Fit one registered spatial development fold or one complete outer comparison."""
import argparse
import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import torch

from magset.image_hybrid import balanced_folds, linked_groups, measure
from magset.native_hybrid import NativeHybrid
from magset.spatial_hybrid import fit_spatial, predict_spatial
from run_breakhis_image_hybrid import LABELS, MANIFEST_SHA256, file_hash, load_cache, original_controls


def write_scores(out,batch):
    ys,batches=batch["y5"],batch["fold"]
    names=[key[:-4] for key in batch if key.endswith("__pm")]
    total,folds=[],[]
    for name in names:
        pm,ps,theta=(batch[name+"__"+s] for s in ("pm","ps","theta"))
        total.append({"method":name,**measure(ys,pm,ps,theta)})
        for fold in np.unique(batches):
            ix=batches==fold
            folds.append({"method":name,"fold":fold,**measure(ys[ix],pm[ix],ps[ix],theta[ix])})
    pd.DataFrame(total).to_csv(out/"scores.csv",index=False)
    pd.DataFrame(folds).to_csv(out/"by-fold.csv",index=False)


def collate(folder):
    sources=[folder/f"fold-{i}" for i in range(4)]
    pieces,roles=[],[]
    for source in sources:
        with np.load(source/"predictions.npz",allow_pickle=False) as z:
            pieces.append({key:z[key] for key in z.files})
        roles.extend(json.loads((source/"roles.json").read_text()))
    out=folder/"pooled"
    out.mkdir(exist_ok=True)
    keys=set(pieces[0])
    assert all(set(piece)==keys for piece in pieces)
    batch={key:np.concatenate([a[key] for a in pieces]) for key in keys}
    assert len(np.unique(batch["idx"]))==len(batch["idx"])==5111
    np.savez_compressed(out/"predictions.npz",**batch)
    (out/"roles.json").write_text(json.dumps(roles))
    write_scores(out,batch)


def trainer(args):
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    if (out/"complete.json").exists():
        raise FileExistsError("Run already finished at "+str(out))
    if file_hash(args.manifest)!=MANIFEST_SHA256:
        raise ValueError("Inventory digest mismatch")
    rows=pd.read_csv(args.manifest).sort_values("relative_path",ignore_index=True)
    paths=rows.relative_path.to_numpy(dtype=str)
    y=rows.subtype_code.map(LABELS).to_numpy(dtype=int)
    with np.load(args.cache/"conch_native.npz") as native:
        groups=linked_groups(rows.patient_group_conservative.to_numpy(),native["pixels"])
    center_u=load_cache(args.previous/"outputs/cache/uni2.npz",paths)
    center_c=load_cache(args.cache/"conch_native.npz",paths)
    with np.load(args.previous/f"outputs/results/split_{args.split}.npz") as z:
        test=z["test_idx"]
    eligible=np.flatnonzero(~np.isin(groups,groups[test]))
    pilot=args.mode=="pilot"
    if pilot:
        assert args.split==0
        held=balanced_folds(eligible,groups,y,4)[args.fold]
        fit=np.setdiff1d(eligible,held)
        k=args.fold
    else:
        fit,held=eligible,test
        k=args.split
    assert not set(groups[fit]) & set(groups[held])
    u,c=[],[]
    hashes={}
    for j in range(5):
        path=args.cache/f"view-{j}.npz"
        with np.load(path) as z:
            np.testing.assert_array_equal(z["paths"],paths)
            assert z["manifest_sha256"].item()==MANIFEST_SHA256 and z["view"].item()==j
            assert z["uni"].shape==(7909,1536) and z["conch"].shape==(7909,512)
            u.append(z["uni"])
            c.append(z["conch"])
        hashes[str(j)]=file_hash(path)
    spatial=[np.stack(u,axis=1),np.stack(c,axis=1)]
    del u,c
    models={"spatial_joint":(spatial,"spatial"),"spatial_uni":(spatial[:1],"spatial"),
            "spatial_conch":(spatial[1:],"spatial")}
    if pilot:
        models.update(center_joint=([center_u[:,None,:],center_c[:,None,:]],"single"),
                      context_joint=([x[:,:1] for x in spatial],"single"))
    predictions={}
    diagnostics={}
    for name,(arrays,mode) in models.items():
        start=time.monotonic()
        print("Fitting",name,flush=True)
        model=fit_spatial([a[fit] for a in arrays],y[fit],groups[fit],mode=mode)
        inp=[a[held] for a in arrays]
        pm,ps=predict_spatial(model,inp)
        weights=out/f"{name}.joblib"
        joblib.dump(model,weights,compress=1)
        rm,rs=predict_spatial(joblib.load(weights),inp)
        np.testing.assert_array_equal(rm,pm)
        np.testing.assert_array_equal(rs,ps)
        predictions[name]=(pm,ps,np.full(len(held),0.5))
        diagnostics[name]={"elapsed_sec":time.monotonic()-start,"sha256":file_hash(weights),
                           **{stage:model[stage]["fit"] for stage in ("gate","subtype")}}
    if pilot:
        model = NativeHybrid.fit(center_u[fit], center_c[fit], y[fit], groups[fit],
                                 rows.magnification.to_numpy()[fit],
                                 {"role": f"fold-{k}", "manifest_sha256": MANIFEST_SHA256,
                                  "train_fields": len(fit), "train_groups": len(np.unique(groups[fit]))})
        weights = out / "native_h1.joblib"
        model.save(weights)
        reloaded = NativeHybrid.load(weights)
        pm, ps = reloaded.predict(center_u[held], center_c[held])
        for actual, expected in zip((pm, ps), model.predict(center_u[held], center_c[held])):
            np.testing.assert_array_equal(actual, expected)
        uni_gate, uni_types = reloaded.uni.predict(center_u[held])
        predictions["native_h1"] = (pm, ps, np.full(len(held), 0.5))
        predictions["native_uni"] = (uni_gate, uni_types["linear"], np.full(len(held), 0.5))
        diagnostics["native_h1"] = {"sha256": file_hash(weights), **model.training}
    else:
        projected=load_cache(args.previous/"outputs/cache/conch.npz",paths)
        predictions.update(original_controls(args.previous,rows,center_u,projected,groups,y,fit,held,k,out))
    batch={"idx":held,"fold":np.full(len(held),k),"y5":y[held]}
    for name,values in predictions.items():
        for key,array in zip(("pm","ps","theta"),values):
            batch[f"{name}__{key}"]=array
    np.savez_compressed(out/"predictions.npz",**batch)
    write_scores(out,batch)
    (out/"roles.json").write_text(json.dumps([{"split":args.split,"fold":k,"train_idx":fit.tolist(),"eval_idx":held.tolist()}]))
    (out/"models.json").write_text(json.dumps(diagnostics))
    (out/"complete.json").write_text(json.dumps({"gpu":torch.cuda.get_device_name(0),"job":os.getenv("SLURM_JOB_ID"),
          "cache_sha256":hashes,"source":file_hash(Path(__file__)),
          "model_source":file_hash(Path(__file__).resolve().parents[1]/"magset/spatial_hybrid.py"),
          "predictions_sha256":file_hash(out/"predictions.npz")},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["pilot","outer","collate"])
    p.add_argument("--split",type=int,choices=range(10),default=0)
    p.add_argument("--fold",type=int,choices=range(4),default=0)
    p.add_argument("--output",type=Path,required=True)
    for name in ("previous","cache","manifest"):
        p.add_argument("--"+name,type=Path)
    args=p.parse_args()
    if args.mode=="collate":
        collate(args.output)
    else:
        trainer(args)
