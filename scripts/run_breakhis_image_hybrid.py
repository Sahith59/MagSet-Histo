"""Run the registered single-field hybrid pilot or one matched BreakHis outer split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from magset.image_hybrid import NativeHeads, balanced_folds, dual_predictions, linked_groups, measure

NOTEBOOK_SHA256 = "43b726a8b1c1d2f7c07df1e452c96ab2273c8232e9900e12a990459333b7c7b2"
MANIFEST_SHA256 = "958893f923a745220fac66f19656bcdbfb38996f70ef8044e1349619f4102e31"
LABELS = {"A":0, "F":0, "PT":0, "TA":0, "DC":1, "LC":2, "MC":3, "PC":4}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def load_cache(path, canonical_paths):
    with np.load(path,allow_pickle=True) as archive:
        paths = archive["paths"].astype(str)
        if len(paths)!=len(canonical_paths) or any(a!=b and not a.endswith("/"+b) for a,b in zip(paths,canonical_paths)):
            raise ValueError(f"{path.name} paths differ from canonical image order")
        matrix = archive["feats"]
        if matrix.ndim!=2 or matrix.shape[0]!=len(paths) or not np.isfinite(matrix).all():
            raise ValueError(f"{path.name} feature integrity check failed")
        return matrix


def original_controls(previous, rows, uni, conch_projected, groups, labels, fit, held, split_number, directory, pilot=False):
    original = previous/"original/ssl_vl_dualstep_breakhis.ipynb"
    if file_hash(original)!=NOTEBOOK_SHA256:
        raise ValueError("Unexpected notebook source for matched controls")
    cells = json.loads(original.read_text())["cells"]
    scope = {"__name__":"__main__"}
    for part in (2,3,4,5,8):
        exec(compile("".join(cells[part]["source"]),f"original-cell-{part}","exec"),scope)
    np.testing.assert_array_equal(scope["Y5"], labels)
    np.testing.assert_array_equal(scope["PAT"], rows.case_id_raw.to_numpy())
    if not pilot:
        np.testing.assert_array_equal(scope["SPLITS"][split_number]["test_idx"],held)
    with np.load(previous/"outputs/shared-prototypes.npz",allow_pickle=False) as proto:
        for key in proto.files:
            scope[key] = float(proto[key]) if key=="LOGIT_SCALE" else proto[key]
    scope["FEATS"] = {"uni2":uni, "conch":conch_projected}
    scope["RES_DIR"] = str(directory)
    inner = balanced_folds(fit, groups, labels, 4, require_all_fitting_classes=not pilot)
    ids = rows.case_id_raw.to_numpy()
    inner_ids = [set(ids[indices]) for indices in inner]
    for indices, chosen_ids in zip(inner,inner_ids):
        np.testing.assert_array_equal(indices, np.flatnonzero(np.isin(ids,list(chosen_ids))))
    split = {"train_idx":fit,"test_idx":held,"inner":inner_ids}

    # The supplied code originally standardizes before CV. Only the fit being
    # evaluated may supply moments for its training and validation tensors.
    standardize = scope["standardize"]
    fit_head = scope["fit_head"]
    standardized = {}
    def grouped_fit(kind,cfg,X,tr,ev_list,seed,dims,return_head=False):
        key = tr.tobytes()
        if key not in standardized:
            standardized[key] = standardize(uni,tr)
        xfit = (X[0],standardized[key]) if isinstance(X,tuple) else standardized[key]
        return fit_head(kind,cfg,xfit,tr,ev_list,seed,dims,return_head=return_head)
    scope["fit_head"] = grouped_fit
    scope["standardize"] = lambda x,tr: x
    outputs, settings = {}, {}
    for name in ("uni2_linear","sslvl"):
        pm,ps,meta = scope["run_method"](name,split,split_number)
        outputs["refit_"+name] = (pm,ps,np.full(len(held),meta["theta"]))
        settings[name] = meta
    (directory/"control-selection.json").write_text(json.dumps({
        "inner_validation_indices":[i.tolist() for i in inner],
        "inner_fit_five_support":[np.bincount(labels[np.setdiff1d(fit,i)],minlength=5).tolist() for i in inner],
        "settings":settings,"notebook_sha256":NOTEBOOK_SHA256},indent=2))
    return outputs


def eligible_candidate(summary, by_fold, variant):
    candidates = [f"uni_{variant}",f"conch_{variant}"]
    single = max(candidates,key=lambda k:summary.loc[k,"five"])
    hybrid, uni = f"hybrid_{variant}",candidates[0]
    h, b, u = (summary.loc[k] for k in (hybrid,single,uni))
    signs = (by_fold.xs(hybrid,level="method").five - by_fold.xs(single,level="method").five)
    conditions = {
        "five_over_best_single": bool(h.five>b.five), "macro_at_least_best_single":bool(h.macro_f1>=b.macro_f1),
        "binary_within_one_point_of_uni":bool(h.binary>=u.binary-1),
        "malignant_sensitivity_within_two_points_of_uni":bool(h.malignant_recall>=u.malignant_recall-2),
        "strict_gain_in_one_fold":bool((signs>0).any())}
    return {"best_single":single,"eligible":all(conditions.values()),"checks":conditions,
            "fold_five_deltas":signs.to_list()}


def run(args):
    started = time.time()
    if file_hash(args.manifest)!=MANIFEST_SHA256:
        raise ValueError("Unrecognized BreakHis manifest")
    rows = pd.read_csv(args.manifest).sort_values("relative_path",ignore_index=True)
    paths = rows.relative_path.to_numpy(dtype=str)
    y5 = rows.subtype_code.map(LABELS).to_numpy(dtype=int)
    if len(rows)!=7909 or len(np.unique(paths))!=7909:
        raise ValueError("Inventory size or path duplication")
    pred_path = args.previous/f"outputs/results/split_{args.split}.npz"
    with np.load(pred_path,allow_pickle=False) as z:
        test = z["test_idx"]
    with np.load(args.native,allow_pickle=False) as visual:
        if visual["manifest_sha256"].item()!=MANIFEST_SHA256:
            raise ValueError("Native cache belongs to a different inventory")
        pixels = visual["pixels"]
    conch = load_cache(args.native, paths)
    uni_path = args.previous/"outputs/cache/uni2.npz"
    uni = load_cache(uni_path, paths)
    assert (uni.shape[1],conch.shape[1])==(1536,512)
    stem = rows.patient_group_conservative.to_numpy()
    groups = linked_groups(stem,pixels)
    eligible = np.flatnonzero(~np.isin(groups,groups[test]))
    zoom = rows.magnification.to_numpy()
    ids = rows.case_id_raw.to_numpy()
    pilot = args.mode=="pilot"
    if pilot and args.split!=0:
        raise ValueError("The pilot is restricted to source split zero")
    if not pilot and args.variant not in ("linear","landmark"):
        raise ValueError("An eligible sealed pilot selection is required")
    folds = balanced_folds(eligible,groups,y5,2) if pilot else [test]
    roles, batches, selections = [], [], []
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    if (out/"complete.json").exists():
        raise FileExistsError(f"Run already completed at {out}")
    for ordinal,held in enumerate(folds):
        fold = ordinal if pilot else args.split
        fit = np.setdiff1d(eligible,held) if pilot else eligible
        assert not set(groups[fit]) & set(groups[held])
        assert not set(pixels[fit]) & set(pixels[held])
        assert not set(ids[fit]) & set(ids[held])
        use_landmarks = pilot or args.variant=="landmark"
        raw = {}
        for name,x in (("uni",uni),("conch",conch)):
            model = NativeHeads.fit(x[fit],y5[fit],groups[fit],zoom[fit],use_landmarks)
            raw[name] = model.predict(x[held])
            dst = out/f"{name}-fold{fold}.joblib"
            joblib.dump(model,dst,compress=1)
            loaded = joblib.load(dst).predict(x[held])
            np.testing.assert_array_equal(loaded[0],raw[name][0])
            for key,ps in loaded[1].items():
                np.testing.assert_array_equal(ps,raw[name][1][key])
        outputs = {}
        for name,(pm,ps) in dual_predictions(raw["uni"],raw["conch"]).items():
            if pilot or name.endswith("_"+args.variant):
                outputs[name] = (pm,ps,np.full(len(held),0.5))
        if not pilot:
            proj = load_cache(args.previous/"outputs/cache/conch.npz",paths)
            outputs.update(original_controls(args.previous,rows,uni,proj,groups,y5,fit,held,fold,out))
        roles.append({"fold":fold,"split":args.split,"train_idx":fit.tolist(),"eval_idx":held.tolist()})
        batch = {"idx":held,"fold":np.full(len(held),fold),"y5":y5[held]}
        for name,(pm,ps,theta) in outputs.items():
            batch.update({name+"__pm":pm,name+"__ps":ps,name+"__theta":theta})
            selections.append({"fold":fold,"method":name,**measure(y5[held],pm,ps,theta)})
        batches.append(batch)
    archive = {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
    methods = [key[:-4] for key in archive if key.endswith("__pm")]
    summary = pd.DataFrame([{"method":name,**measure(archive["y5"],archive[name+"__pm"],archive[name+"__ps"],
                                                    archive[name+"__theta"])} for name in methods]).set_index("method")
    by_fold = pd.DataFrame(selections).set_index(["fold","method"])
    np.savez_compressed(out/"predictions.npz",**archive)
    (out/"roles.json").write_text(json.dumps(roles))
    summary.to_csv(out/"scores.csv")
    by_fold.to_csv(out/"by-fold.csv")
    if pilot:
        reviews = {v:eligible_candidate(summary,by_fold,v) for v in ("linear","landmark")}
        advancing = [v for v,r in reviews.items() if r["eligible"]]
        winner = max(advancing,key=lambda v:summary.loc["hybrid_"+v,"five"]) if advancing else None
        (out/"gate.json").write_text(json.dumps({"selected":winner,"candidates":reviews},indent=2))
    recorded = {"mode":args.mode,"split":args.split,"variant":args.variant,
                "unique_rgb":len(np.unique(pixels)),"stems":len(np.unique(stem)),"components":len(np.unique(groups)),
                "eligible_training_fields":len(eligible),"eligible_groups":len(np.unique(groups[eligible])),
                "job":os.environ.get("SLURM_JOB_ID"),"elapsed_seconds":time.time()-started,
                "hashes":{"manifest":MANIFEST_SHA256,"uni":file_hash(uni_path),"conch":file_hash(args.native),
                          "runner":file_hash(Path(__file__)),"model":file_hash(Path(__file__).resolve().parents[1]/"magset/image_hybrid.py"),
                          "test_file":file_hash(pred_path),"predictions":file_hash(out/"predictions.npz")}}
    (out/"provenance.json").write_text(json.dumps(recorded,indent=2))
    (out/"complete.json").write_text(json.dumps({"rows":len(archive["y5"]),"methods":methods}))
    print(summary.round(4).to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("pilot","outer"))
    parser.add_argument("--split",type=int,choices=range(10),default=0)
    parser.add_argument("--variant",choices=("linear","landmark"))
    for arg in ("manifest","previous","native","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    run(parser.parse_args())
