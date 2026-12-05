"""R1: adapt UNI2-h end to end (optionally fused with frozen CONCH) on one Lang split; save held-out predictions.

Validation rows come first in `held`. Only validation rows are used to choose anything inside this script
(the per-split checkpoint). Test predictions are written for later scoring and are never read here.
"""
import argparse
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import torch

from magset.r1_adapt import (RECIPES, TTA_FLIPS, augmented_work, build_conch, build_model, build_uni, clean_work,
                             decide, dual_loss, lang_split, sample_weights, subtype_offset)
from magset.native_fields import CONCH_SHA256, UNI_SHA256, digest
from scripts.run_breakhis_image_hybrid import LABELS, MANIFEST_SHA256


def param_groups(model, recipe, steps_per_epoch, total):
    last = len(model.uni.vit.blocks) - 1
    groups = {}
    for name, p in model.trainable().items():
        head = name.startswith("head.")
        found = re.search(r"blocks\.(\d+)\.", name)
        depth = 0 if head or not found else last - int(found.group(1))
        lr = recipe["lr_head"] if head else recipe["lr_enc"] * recipe["llrd"] ** depth
        decay = recipe["wd"] if p.ndim >= 2 else 0.
        groups.setdefault((head, lr, decay), []).append(p)
    out, lambdas = [], []
    for (head, lr, decay), params in groups.items():
        warm = max(1, int((.25 if head else recipe["warmup"]) * steps_per_epoch))
        out.append({"params": params, "lr": lr, "weight_decay": decay})
        lambdas.append(lambda s, w=warm: min(1., (s + 1) / w) * .5 * (1 + math.cos(math.pi * min(s, total) / total)))
    return out, lambdas


class Ema:
    def __init__(self, params, decay):
        self.params, self.decay = params, decay
        self.shadow = {k: p.detach().clone() for k, p in params.items()}

    @torch.no_grad()
    def update(self):
        for k, p in self.params.items():
            self.shadow[k].lerp_(p.detach(), 1 - self.decay)

    @torch.no_grad()
    def swap(self):
        for k, p in self.params.items():
            held = p.detach().clone()
            p.copy_(self.shadow[k])
            self.shadow[k].copy_(held)


@torch.no_grad()
def predict(model, fields, index, chunk=48):
    model.eval()
    pm, ps = np.zeros((len(TTA_FLIPS), len(index))), np.zeros((len(TTA_FLIPS), len(index), 4))
    for start in range(0, len(index), chunk):
        part = slice(start, start + chunk)
        work = clean_work(torch.from_numpy(fields[index[part]]).cuda(non_blocking=True))
        for view, dims in enumerate(TTA_FLIPS):
            gate, subtype = model(work.flip(dims) if dims else work)
            pm[view, part] = gate.float().softmax(1)[:, 1].cpu().numpy()
            ps[view, part] = subtype.float().softmax(1).cpu().numpy()
    return {"clean": (pm[0], ps[0]), "tta": (pm.mean(0), ps.mean(0))}


def val_scores(pred, y_val):
    n = len(y_val)
    d = decide(pred[0][:n], pred[1][:n])
    return {"five": float(100 * (d == y_val).mean()), "binary": float(100 * ((d > 0) == (y_val > 0)).mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "previous", "fields", "uni-weights", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--conch-weights", type=Path)
    p.add_argument("--recipe", choices=sorted(RECIPES), required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--seed", type=int, default=812)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--last-epoch", type=int, help="stop after this evaluated epoch (the LR schedule is unchanged)")
    args = p.parse_args()
    recipe = dict(RECIPES[args.recipe])
    arch = "uni" if args.conch_weights is None else "concat"
    tag = f"{arch}-r1{args.recipe}"
    target = args.output / f"{tag}-{args.split}.npz"
    if target.exists():
        raise FileExistsError(target)
    start = time.time()
    if digest(args.manifest) != MANIFEST_SHA256:
        raise ValueError("Manifest differs from the registered inventory")
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    y = rows.subtype_code.map(LABELS).to_numpy(np.int64)
    ids, subtypes = rows.case_id_raw.to_numpy(), rows.subtype_code.to_numpy()
    with np.load(args.previous / f"outputs/results/split_{args.split}.npz", allow_pickle=True) as z:
        outer = z["test_idx"]
    fit, val, test = lang_split(ids, subtypes, outer, args.split)
    stop = recipe["epochs"]
    if args.last_epoch is not None:
        if args.last_epoch not in recipe["eval_epochs"]:
            raise ValueError("--last-epoch must be an evaluated epoch")
        stop = args.last_epoch
        recipe["eval_epochs"] = tuple(e for e in recipe["eval_epochs"] if e <= stop)
    if args.smoke:
        stop = 2
        recipe.update(epochs=2, eval_epochs=(1, 2))
        fit = np.sort(np.random.default_rng(0).choice(fit, 160, replace=False))
        val, test = val[:40], test[:40]
    held = np.concatenate([val, test])
    fields = np.load(args.fields)
    if fields.shape != (len(y), 460, 700, 3) or fields.dtype != np.uint8:
        raise ValueError(f"Unexpected field cache {fields.shape} {fields.dtype}")
    print("loaded", round(time.time() - start), "s", flush=True)

    torch.manual_seed(args.seed)
    if digest(args.uni_weights) != UNI_SHA256:
        raise ValueError("Unexpected UNI2-h weights")
    conch = None
    if args.conch_weights is not None:
        if digest(args.conch_weights) != CONCH_SHA256:
            raise ValueError("Unexpected CONCH weights")
        conch = build_conch(args.conch_weights)
    model = build_model(recipe, build_uni(args.uni_weights), conch, torch.bfloat16, amp=True).cuda()
    trainable = model.trainable()
    print("trainable parameters", sum(p.numel() for p in trainable.values()), flush=True)

    steps_per_epoch = math.ceil(len(fit) / recipe["batch"])
    total = steps_per_epoch * recipe["epochs"]
    groups, lambdas = param_groups(model, recipe, steps_per_epoch, total)
    optimizer = torch.optim.AdamW(groups, betas=(.9, .999))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
    ema = Ema(trainable, recipe["ema"])
    mal = y[fit] > 0
    w_gate = torch.as_tensor(sample_weights(mal.astype(int), ids[fit]), dtype=torch.float32, device="cuda")
    w_sub = np.zeros(len(fit))
    w_sub[mal] = sample_weights(y[fit][mal] - 1, ids[fit][mal])
    offset = None
    if recipe["la_tau"]:
        offset = torch.as_tensor(subtype_offset(y[fit][mal], w_sub[mal], recipe["la_tau"]), dtype=torch.float32, device="cuda")
        print("subtype logit offset", offset.tolist(), flush=True)
    w_sub = torch.as_tensor(w_sub, dtype=torch.float32, device="cuda")
    labels = torch.as_tensor(y[fit], device="cuda")
    rng, generator = np.random.default_rng(args.seed), torch.Generator(device="cuda").manual_seed(args.seed)

    predictions, log, states = {}, {"epochs": {}}, args.output / "states"
    states.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, stop + 1):
        model.train()
        tick, losses = time.time(), []
        for chunk in np.array_split(rng.permutation(len(fit)), steps_per_epoch):
            chunk = np.sort(chunk)
            fields_batch = torch.from_numpy(fields[fit[chunk]]).cuda(non_blocking=True)
            position = torch.as_tensor(chunk, device="cuda")
            work = augmented_work(fields_batch, recipe, generator)
            gate, subtype = model(work)
            loss = dual_loss(gate.float(), subtype.float(), labels[position], w_gate[position], w_sub[position],
                             recipe["smoothing"], offset)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.)
            optimizer.step()
            schedule.step()
            ema.update()
            losses.append(loss.item())
        entry = {"loss": float(np.mean(losses)), "train_s": round(time.time() - tick)}
        if epoch in recipe["eval_epochs"]:
            ema.swap()
            tick = time.time()
            for mode, value in predict(model, fields, held).items():
                predictions[f"{tag}-e{epoch}-{mode}"] = value
                entry["val_" + mode] = val_scores(value, y[val])
            entry["eval_s"] = round(time.time() - tick)
            torch.save({k: v.detach().float().cpu() for k, v in model.trainable().items()},
                       states / f"{tag}-{args.split}-e{epoch}.pt")
            ema.swap()
        log["epochs"][epoch] = entry
        print("epoch", epoch, json.dumps(entry), flush=True)

    chosen = {}
    for mode in ("clean", "tta"):
        best = max(recipe["eval_epochs"], key=lambda e: log["epochs"][e]["val_" + mode]["five"])
        predictions[f"{tag}-valsel-{mode}"], chosen[mode] = predictions[f"{tag}-e{best}-{mode}"], best
    arrays = {"held": held, "n_val": len(val), "y5": y[held], "patient": ids[held].astype(str), "fit": fit}
    for arm, (pm, ps) in predictions.items():
        if not (np.isfinite(pm).all() and np.isfinite(ps).all() and len(pm) == len(held)):
            raise ValueError("Invalid predictions: " + arm)
        arrays[arm + "__pm"], arrays[arm + "__ps"] = pm, ps
    np.savez_compressed(target, **arrays)
    log.update(recipe=recipe, stopped_after=stop, chosen_by_validation=chosen, seconds=round(time.time() - start), seed=args.seed,
               photos=[len(fit), len(val), len(test)], device=torch.cuda.get_device_name(0))
    target.with_suffix(".json").write_text(json.dumps(log, default=list))
    print("done", round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main()
