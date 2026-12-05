"""Lang-count patient split with the held-out 30% cut into validation and test. One answer per photo."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from magset.attention_heads import TECHNIQUES
from magset.hybrid_svm import fit_svm
from scripts.run_attention_hybrid import EIGHT, EPOCHS, SEEDS, decide, load_inputs, load_tokens, predict, train


def patient_halves(ids, subtypes, held, split):
    """Validation gets 5 DC, 1 LC, 1 MC, 1 PC and 3 benign IDs. Test gets the rest."""
    rng = np.random.RandomState(20_000 + split)
    rarity = {s: len(set(ids[subtypes == s])) for s in EIGHT}
    primary = {i: min(set(subtypes[ids == i]), key=lambda s: rarity[s]) for i in sorted(set(ids[held]))}
    validation = set()
    for kinds, take in ((EIGHT[:4], 3), (("DC",), 5), (("LC",), 1), (("MC",), 1), (("PC",), 1)):
        pool = sorted(i for i, s in primary.items() if s in kinds)
        rng.shuffle(pool)
        validation.update(pool[:take])
    in_val = np.isin(ids[held], list(validation))
    return held[in_val], held[~in_val]


def xgb_pair(versions, y, fit, held):
    """Lang's two boosted classifiers. Training rows are the five versions of each training photo."""
    import xgboost as xgb
    settings = dict(n_estimators=300, max_depth=6, learning_rate=.1, subsample=.8, colsample_bytree=.5,
                    tree_method="hist", device="cuda", random_state=812)
    x, t = np.concatenate([v[fit] for v in versions]), np.tile(y[fit], len(versions))
    gate = xgb.XGBClassifier(objective="binary:logistic", **settings).fit(x, (t > 0).astype(int))
    sub = xgb.XGBClassifier(objective="multi:softprob", **settings).fit(x[t > 0], t[t > 0] - 1)
    query = versions[0][held]
    return gate.predict_proba(query)[:, 1], sub.predict_proba(query)


def svm_pair(blocks, y, groups, fit, held):
    mal, query = fit[y[fit] > 0], tuple(b[held] for b in blocks)
    gate = fit_svm(tuple(b[fit] for b in blocks), (y[fit] > 0).astype(np.int64), groups[fit], fit)
    sub = fit_svm(tuple(b[mal] for b in blocks), y[mal], groups[mal], mal)
    return gate.predict_scores(query), sub.predict_scores(query)


def neural(kind, name, tokens, y, groups, fit, held, n_val, proto):
    """Two seeds, four checkpoints. Validation rows alone choose the checkpoint."""
    def score(model):
        runs = [predict(model, tokens, held, kind, v) for v in range(5)]
        return {"clean": runs[0], "tta": tuple(np.mean([r[i] for r in runs], axis=0) for i in (0, 1))}

    runs = [train(kind, name, tokens, y, groups, fit, held, s, proto, EPOCHS, score) for s in SEEDS]
    out, chosen = {}, {}
    for mode in ("clean", "tta"):
        mean = {e: tuple(np.mean([r[e][mode][i] for r in runs], axis=0) for i in (0, 1)) for e in EPOCHS}
        hits = {e: int((decide(*mean[e])[:n_val] == y[held[:n_val]]).sum()) for e in EPOCHS}
        best = max(EPOCHS, key=lambda e: hits[e])
        out[mode], chosen[mode] = mean[best], best
    return out, chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "previous", "conch-cache", "lang-tokens", "field-tokens", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--split", type=int, required=True)
    args = p.parse_args()
    target = args.output / f"lang-{args.split}.npz"
    if target.exists():
        raise FileExistsError(target)
    start = time.time()
    rows, y, groups, center = load_inputs(args)
    ids, subtypes = rows.case_id_raw.to_numpy(), rows.subtype_code.to_numpy()
    with np.load(args.previous / f"outputs/results/split_{args.split}.npz", allow_pickle=True) as z:
        outer = np.sort(z["test_idx"])
    fit = np.setdiff1d(np.arange(len(y)), outer)
    val, test = patient_halves(ids, subtypes, outer, args.split)
    sides = [set(ids[s]) for s in (fit, val, test)]
    if len(set.union(*sides)) != 81 or [len(s) for s in sides] != [58, 11, 12]:
        raise ValueError(f"Patient IDs overlap or counts differ: {[len(s) for s in sides]}")
    held = np.concatenate([val, test])
    read = lambda folder, key: [np.load(folder / f"v{v}-{key}.npy").astype(np.float32) for v in range(5)]
    uni, conch = read(args.lang_tokens, "uni_vec"), read(args.lang_tokens, "conch_vec")
    predictions = {"lang_resnet_xgb": xgb_pair(read(args.lang_tokens, "resnet"), y, fit, held),
                   "uni_xgb": xgb_pair(uni, y, fit, held),
                   "joint_xgb": xgb_pair([np.concatenate(p, 1) for p in zip(uni, conch)], y, fit, held),
                   "uni_svm": svm_pair(center[:1], y, groups, fit, held),
                   "joint_svm": svm_pair(center, y, groups, fit, held)}
    print("references", round(time.time() - start), "s", flush=True)
    with np.load(args.previous / "outputs/shared-prototypes.npz") as z:
        proto = (torch.tensor(z["T8_KNOW"], dtype=torch.float32), float(z["LOGIT_SCALE"]))
    info = {}
    for source, folder in (("lang", args.lang_tokens), ("field", args.field_tokens)):
        tokens = load_tokens(folder)
        for kind in ("uni", "concat", "sslvl"):
            for name in TECHNIQUES:
                modes, info[f"{kind}-{source}-{name}"] = neural(kind, name, tokens, y, groups, fit, held, len(val), proto)
                for mode, value in modes.items():
                    predictions[f"{kind}-{source}-{name}-{mode}"] = value
            parts = [predictions["uni_svm" if kind == "uni" else "joint_svm"]]
            parts += [predictions[f"{kind}-{source}-{n}-tta"] for n in TECHNIQUES]
            predictions[f"{kind}-{source}-blend"] = tuple(np.mean([q[i] for q in parts], axis=0) for i in (0, 1))
        print(source, round(time.time() - start), "s", flush=True)
        del tokens
        torch.cuda.empty_cache()
    arrays = {"fit": fit, "held": held, "n_val": len(val), "y5": y[held], "patient": ids[held].astype(str)}
    for arm, (pm, ps) in predictions.items():
        if not (np.isfinite(pm).all() and np.isfinite(ps).all() and len(pm) == len(held)):
            raise ValueError("Invalid predictions: " + arm)
        arrays[arm + "__pm"], arrays[arm + "__ps"] = pm, ps
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    target.with_suffix(".json").write_text(json.dumps({"epochs": info, "seconds": time.time() - start,
                                                       "photos": [len(fit), len(val), len(test)]}))


if __name__ == "__main__":
    main()
