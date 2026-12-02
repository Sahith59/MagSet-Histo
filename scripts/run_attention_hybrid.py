"""Fit every fixed arm on one split and save one prediction per held-out photo."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
from torch.nn import functional as F

from magset.attention_heads import TECHNIQUES, DualStep
from magset.hybrid_svm import fit_svm
from magset.image_hybrid import NativeHeads, NativeSpace, balanced_folds, dual_predictions, fit_probe, linked_groups, unit_rows
from scripts.run_breakhis_image_hybrid import LABELS, load_cache

EPOCHS, BATCH, INNER, SEEDS = (5, 10, 20, 30), 256, 3, (812, 813)
KEYS = ("uni_vec", "uni_tok", "conch_vec", "conch_text", "conch_tok")
EIGHT = ("A", "F", "PT", "TA", "DC", "LC", "MC", "PC")


def load_inputs(args):
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    paths = rows.relative_path.to_numpy(dtype=str)
    y = rows.subtype_code.map(LABELS).to_numpy(np.int64)
    center = (load_cache(args.previous / "outputs/cache/uni2.npz", paths), load_cache(args.conch_cache, paths))
    with np.load(args.conch_cache, allow_pickle=False) as z:
        pixels = z["pixels"]
    groups = linked_groups(rows.patient_group_conservative.to_numpy(), pixels)
    return rows, y, groups, center


def outer_split(args, rows, y, groups):
    everything = np.arange(len(y))
    if args.protocol.startswith("zip"):
        with np.load(args.previous / f"outputs/results/split_{args.split}.npz", allow_pickle=True) as z:
            held = np.sort(z["test_idx"])
        # zipexact keeps the ZIP's own rows: filename IDs are disjoint, related stems may cross.
        fit = np.setdiff1d(everything, held) if args.protocol == "zipexact" else np.flatnonzero(~np.isin(groups, groups[held]))
    elif args.protocol == "group":
        held = np.sort(balanced_folds(everything, groups, y, 10)[args.split])
        fit = np.setdiff1d(everything, held)
    else:
        fit, held = map(np.sort, train_test_split(everything, test_size=.2, random_state=42, stratify=rows.subtype_code))
    ids = rows.case_id_raw.to_numpy()
    if args.protocol == "zipexact" and np.intersect1d(ids[fit], ids[held]).size:
        raise ValueError("Filename ID overlap between fitting and evaluation")
    if args.protocol in ("zip", "group") and np.intersect1d(groups[fit], groups[held]).size:
        raise ValueError("Specimen overlap between fitting and evaluation")
    return fit, held


def inner_folds(args, fit, y, groups):
    if args.protocol == "random":
        return [fit[v] for _, v in StratifiedKFold(INNER, shuffle=True, random_state=812).split(fit, y[fit])]
    return balanced_folds(fit, groups, y, INNER, require_all_fitting_classes=False)


def sample_weights(labels, groups):
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / np.sqrt(np.bincount(labels)[labels] * counts[index])
    return w / w.mean()


def whitened(x, y, groups, ridge=.3):
    means, centers = [], []
    for c in range(5):
        block = [x[(y == c) & (groups == g)].mean(0) for g in np.unique(groups[y == c])]
        means += block
        centers += [np.mean(block, axis=0)] * len(block)
    spread = np.stack(means) - np.stack(centers)
    value, vector = np.linalg.eigh(spread.T @ spread / len(spread))
    value = np.maximum(value, 0)
    level = ridge * value[value > 1e-12].mean()
    return (vector / np.sqrt(value + level)) @ vector.T * np.sqrt(level)


def whitened_arm(blocks, y, groups, fit, held):
    spaces = [NativeSpace.fit(b[fit]) for b in blocks]
    def joined(ix):
        return np.concatenate([s.transform(b[ix]) for s, b in zip(spaces, blocks)], 1) / np.sqrt(len(blocks))
    x, q = joined(fit), joined(held)
    w = whitened(x.astype(np.float64), y[fit], groups[fit])
    x, q = unit_rows(x @ w), unit_rows(q @ w)
    mal = y[fit] > 0
    gate = fit_probe(x, mal.astype(int), groups[fit])
    sub = fit_probe(x[mal], y[fit][mal] - 1, groups[fit][mal])
    return gate.predict_proba(q)[:, 1], sub.predict_proba(q)


def classical_arms(center, rows, y, groups, fit, held):
    zoom = rows.magnification.to_numpy()
    heads = [NativeHeads.fit(m[fit], y[fit], groups[fit], zoom[fit], False) for m in center]
    blend = dual_predictions(*(h.predict(m[held]) for h, m in zip(heads, center)))
    out = {"linear_uni": blend["uni_linear"], "linear_h1": blend["hybrid_linear"]}
    mal = fit[y[fit] > 0]
    for name, blocks in (("uni", center[:1]), ("joint", center)):
        query = tuple(b[held] for b in blocks)
        gate = fit_svm(tuple(b[fit] for b in blocks), (y[fit] > 0).astype(np.int64), groups[fit], fit)
        sub = fit_svm(tuple(b[mal] for b in blocks), y[mal], groups[mal], mal)
        out["svm_" + name] = (gate.predict_scores(query), sub.predict_scores(query))
        out["whiten_" + name] = whitened_arm(blocks, y, groups, fit, held)
    return out


def load_tokens(folder):
    """Every version on the GPU in half precision: (versions, photos, ...)."""
    return {k: torch.stack([torch.from_numpy(np.load(folder / f"v{v}-{k}.npy")).half() for v in range(5)]).cuda() for k in KEYS}


def batch_of(tokens, version, index, kind):
    keys = KEYS[:2] if kind == "uni" else KEYS
    return {k: tokens[k][version, index].float() for k in keys}


@torch.inference_mode()
def predict(model, tokens, index, kind, version=0):
    model.eval()
    pm, ps = [], []
    for part in torch.as_tensor(index, device="cuda").split(512):
        gate, sub, _ = model(batch_of(tokens, torch.full_like(part, version), part, kind))
        pm.append(gate.softmax(1)[:, 1])
        ps.append(sub.softmax(1))
    return torch.cat(pm).double().cpu().numpy(), torch.cat(ps).double().cpu().numpy()


def train(kind, name, tokens, y, groups, fit, held, seed, proto, checkpoints, score=None):
    torch.manual_seed(seed)
    model = DualStep(kind, name, proto[0], proto[1]).cuda()
    last = max(checkpoints)
    steps = last * int(np.ceil(len(fit) / BATCH))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    index = torch.as_tensor(fit, device="cuda")
    target = torch.as_tensor(y[fit], device="cuda")
    mal = y[fit] > 0
    wg = torch.as_tensor(sample_weights(mal.astype(int), groups[fit]), device="cuda", dtype=torch.float32)
    ws = np.zeros(len(fit))
    ws[mal] = sample_weights(y[fit][mal] - 1, groups[fit][mal])
    ws = torch.as_tensor(ws, device="cuda", dtype=torch.float32)
    result = {}
    for epoch in range(1, last + 1):
        model.train()
        for part in torch.randperm(len(fit), device="cuda").split(BATCH):
            version = torch.randint(0, 5, (len(part),), device="cuda")
            gate, sub, penalty = model(batch_of(tokens, version, index[part], kind))
            t = target[part]
            loss = .5 * (wg[part] * F.cross_entropy(gate, (t > 0).long(), reduction="none")).mean()
            m = t > 0
            loss = loss + .5 * (ws[part][m] * F.cross_entropy(sub[m], t[m] - 1, reduction="none")).sum() / m.sum().clamp_min(1)
            loss = loss + penalty
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
        if epoch in checkpoints:
            result[epoch] = score(model) if score else predict(model, tokens, held, kind)
    return result


def decide(pm, ps):
    return np.where(pm >= .5, ps.argmax(1) + 1, 0)


def neural_arm(kind, name, tokens, y, groups, fit, held, folds, proto):
    hits = dict.fromkeys(EPOCHS, 0)
    for inner in folds:
        scores = train(kind, name, tokens, y, groups, np.setdiff1d(fit, inner), inner, SEEDS[0], proto, EPOCHS)
        for e in EPOCHS:
            hits[e] += int((decide(*scores[e]) == y[inner]).sum())
    best = max(EPOCHS, key=lambda e: hits[e])
    runs = [train(kind, name, tokens, y, groups, fit, held, s, proto, (best,))[best] for s in SEEDS]
    return tuple(np.mean([r[i] for r in runs], axis=0) for i in (0, 1)), {"epoch": best, "inner_hits": hits, "inner_n": len(fit)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "previous", "conch-cache", "tokens", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--protocol", choices=("zip", "zipexact", "group", "random"), required=True)
    p.add_argument("--split", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    target = args.output / f"{args.protocol}-{args.split}.npz"
    if target.exists():
        raise FileExistsError(target)
    start = time.time()
    rows, y, groups, center = load_inputs(args)
    fit, held = outer_split(args, rows, y, groups)
    if args.smoke:  # technical check on fitting rows only
        held = balanced_folds(fit, groups, y, 4)[0]
        fit = np.setdiff1d(fit, held)
    predictions = classical_arms(center, rows, y, groups, fit, held)
    with np.load(args.previous / "outputs/shared-prototypes.npz") as z:
        proto = (torch.tensor(z["T8_KNOW"], dtype=torch.float32), float(z["LOGIT_SCALE"]))
    tokens = load_tokens(args.tokens)
    folds = inner_folds(args, fit, y, groups)
    info = {}
    for kind in ("uni", "concat", "sslvl"):
        for name in TECHNIQUES[:2] if args.smoke else TECHNIQUES:
            arm = f"{kind}_{name}"
            predictions[arm], info[arm] = neural_arm(kind, name, tokens, y, groups, fit, held, folds, proto)
            print(arm, info[arm], round(time.time() - start), "s", flush=True)
    if not args.smoke:
        for final, arms in (("final_uni", ["svm_uni"] + [f"uni_{t}" for t in TECHNIQUES[1:]]),
                            ("final_hybrid", ["svm_joint"] + [f"sslvl_{t}" for t in TECHNIQUES[1:]])):
            predictions[final] = tuple(np.mean([predictions[a][i] for a in arms], axis=0) for i in (0, 1))
    arrays = {"fit": fit, "held": held, "y5": y[held], "zoom": rows.magnification.to_numpy()[held], "group": groups[held].astype(str)}
    for arm, (pm, ps) in predictions.items():
        if not (np.isfinite(pm).all() and np.isfinite(ps).all() and len(pm) == len(held)):
            raise ValueError("Invalid predictions: " + arm)
        arrays[arm + "__pm"], arrays[arm + "__ps"] = pm, ps
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    target.with_suffix(".json").write_text(json.dumps({"info": info, "seconds": time.time() - start, "fit": len(fit), "held": len(held)}))
    if args.smoke:
        print({a: round(float((decide(*v) == y[held]).mean()), 3) for a, v in predictions.items()})


if __name__ == "__main__":
    main()
