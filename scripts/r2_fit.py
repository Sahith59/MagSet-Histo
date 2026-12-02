"""R2: fit frozen-feature dual-step heads on every Lang split and save validation-first predictions."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from magset.r2_heads import R2Head, balanced_weights, decide
from scripts.run_attention_hybrid import load_inputs
from scripts.run_lang_protocol import patient_halves

EPOCHS, BATCH, SEEDS = (5, 10, 20, 30), 256, (812, 813)
FIELD = ("uni_vec", "uni_tok", "conch_vec", "conch_text", "conch_tok")
NATIVE = ("tile_uni", "field_uni", "field_grid", "tile_conch")
R = {"cls12": 0, "mean12": 1, "cls16": 2, "mean16": 3, "cls20": 4, "mean20": 5, "cls": 6, "mean": 7, "reg": 8}

FV, FT = ("fv", "field/uni_vec", None, "vec"), ("ft", "field/uni_tok", None, "grid")
CV, CT = ("cv", "field/conch_vec", None, "vec"), ("ct", "field/conch_tok", None, "grid")
LV, LT = ("lv", "lang/uni_vec", None, "vec"), ("lt", "lang/uni_tok", None, "grid")
LCV, LCT = ("lcv", "lang/conch_vec", None, "vec"), ("lct", "lang/conch_tok", None, "grid")
NV, NG = ("nv", "native/field_uni", R["cls"], "vec"), ("ng", "native/field_grid", None, "grid")
NM = ("nm", "native/field_uni", R["mean"], "vec")
NL = ("nl", "native/field_uni", [R["cls12"], R["cls16"], R["cls20"]], "vec")
NLM = ("nlm", "native/field_uni", [R["mean12"], R["mean16"], R["mean20"]], "vec")
TS = ("ts", "native/tile_uni", R["cls"], "set")
TM = ("tm", "native/tile_uni", R["mean"], "set")
TL = ("tl", "native/tile_uni", R["cls16"], "set")
TC = ("tc", "native/tile_conch", 0, "set")
TCM = ("tcm", "native/tile_conch", 0, "setmean")

CONFIGS = {
    "base": dict(inputs=[FV, FT]),
    "base_pw": dict(inputs=[FV, FT], weights="patient"),
    "base_none": dict(inputs=[FV, FT], technique="none"),
    "base_lin": dict(inputs=[FV, FT], technique="none", linear=True),
    "joint": dict(inputs=[FV, FT, CV, CT]),
    "joint_lang": dict(inputs=[LV, LT, LCV, LCT]),
    "nat": dict(inputs=[NV, NG]),
    "nat_layers": dict(inputs=[NV, NL, NG]),
    "nat_mean": dict(inputs=[NV, NM, NLM, NG]),
    "tiles": dict(inputs=[TS, TM]),
    "tiles_layers": dict(inputs=[TS, TL]),
    "multi": dict(inputs=[FV, FT, NV, NG, TS]),
    "multi_layers": dict(inputs=[FV, FT, NV, NL, NG, TS]),
    "multi_joint": dict(inputs=[FV, FT, NV, NG, TS, CV, CT, TC]),
    "nat_joint": dict(inputs=[NV, NG, TS, CV, CT, TC]),
    "joint_tc": dict(inputs=[FV, FT, CV, CT, TCM]),
    "base_mix": dict(inputs=[FV, FT], mixup=.4),
    "base_pw_mix": dict(inputs=[FV, FT], weights="patient", mixup=.4),
    "base_wide": dict(inputs=[FV, FT], channels=512, dropout=.6, weights="patient"),
    "nat_lin": dict(inputs=[NV, NL], technique="none", linear=True),
    "nat_pw": dict(inputs=[NV, NG], weights="patient"),
    "multi_pw": dict(inputs=[FV, FT, NV, NG, TS], weights="patient"),
    "multi_joint_pw": dict(inputs=[FV, FT, NV, NG, TS, CV, CT, TC], weights="patient"),
    "base_mix1": dict(inputs=[FV, FT], mixup=1.),
    "base_mix2": dict(inputs=[FV, FT], mixup=.2),
    "joint_mix": dict(inputs=[FV, FT, CV, CT], mixup=.4),
    "joint_lang_mix": dict(inputs=[LV, LT, LCV, LCT], mixup=.4),
    "lang_mix": dict(inputs=[LV, LT], mixup=.4),
    "nat_mix": dict(inputs=[NV, NG], mixup=.4),
    "nat_layers_mix": dict(inputs=[NV, NL, NG], mixup=.4),
    "tiles_mix": dict(inputs=[TS, TM], mixup=.4),
    "multi_mix": dict(inputs=[FV, FT, NV, NG, TS], mixup=.4),
    "multi_joint_mix": dict(inputs=[FV, FT, NV, NG, TS, CV, CT, TC], mixup=.4),
    "base_mix_drop": dict(inputs=[FV, FT], mixup=.4, dropout=.6),
}


def take(store, key, version, rows, readout):
    x = store[key]
    x = x[version.clamp_max(len(x) - 1), rows]
    if readout is None:
        return x.float()
    if isinstance(readout, list):
        x = x[..., readout, :]
        return x.flatten(-2).float()
    return x[..., readout, :].float()


def widths(store, inputs):
    out = []
    for name, key, readout, kind in inputs:
        dim = store[key].shape[-1] * (len(readout) if isinstance(readout, list) else 1)
        out.append((name, kind, dim))
    return out


def batch_of(store, inputs, version, rows):
    return {name: take(store, key, version, rows, r) for name, key, r, _ in inputs}


@torch.inference_mode()
def predict(model, store, inputs, index, version):
    model.eval()
    pm, ps = [], []
    for part in torch.as_tensor(index, device="cuda").split(512):
        gate, sub = model(batch_of(store, inputs, torch.full_like(part, version), part))
        pm.append(gate.softmax(1)[:, 1])
        ps.append(sub.softmax(1))
    return torch.cat(pm).double().cpu().numpy(), torch.cat(ps).double().cpu().numpy()


def score_modes(model, store, inputs, held, versions):
    runs = [predict(model, store, inputs, held, v) for v in range(versions)]
    return {"clean": runs[0], "tta": tuple(np.mean([r[i] for r in runs], axis=0) for i in (0, 1))}


def train(cfg, store, y, groups, fit, held, seed, versions, states=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    inputs = cfg["inputs"]
    model = R2Head(widths(store, inputs), cfg.get("technique", "globalctx"), cfg.get("channels", 256),
                   cfg.get("dropout", .4), cfg.get("linear", False)).cuda()
    last = max(EPOCHS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 3e-4), weight_decay=cfg.get("wd", .05))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, last * int(np.ceil(len(fit) / BATCH)))
    index, target = torch.as_tensor(fit, device="cuda"), torch.as_tensor(y[fit], device="cuda")
    mal = y[fit] > 0
    mode = cfg.get("weights", "sqrt")
    wg = torch.as_tensor(balanced_weights(mal.astype(int), groups[fit], mode), device="cuda", dtype=torch.float32)
    ws = np.zeros(len(fit))
    ws[mal] = balanced_weights(y[fit][mal] - 1, groups[fit][mal], mode)
    ws = torch.as_tensor(ws, device="cuda", dtype=torch.float32)
    mixup = cfg.get("mixup", 0.)
    result = {}
    for epoch in range(1, last + 1):
        model.train()
        for part in torch.randperm(len(fit), device="cuda").split(BATCH):
            version = torch.randint(0, versions, (len(part),), device="cuda")
            batch = batch_of(store, inputs, version, index[part])
            t = target[part]
            if mixup:
                x = model.embed(batch)
                lam = float(rng.beta(mixup, mixup))
                perm = torch.randperm(len(part), device="cuda")
                x = lam * x + (1 - lam) * x[perm]
                gate, sub = model.gate(x), model.subtype(x)
                pairs = ((lam, None), (1 - lam, perm))
            else:
                gate, sub = model(batch)
                pairs = ((1., None),)
            loss = 0.
            for weight, order in pairs:
                tt = t if order is None else t[order]
                wgp = wg[part] if order is None else wg[part][order]
                wsp = ws[part] if order is None else ws[part][order]
                m = tt > 0
                loss = loss + weight * .5 * (wgp * F.cross_entropy(gate, (tt > 0).long(), reduction="none")).mean()
                loss = loss + weight * .5 * (wsp[m] * F.cross_entropy(sub[m], tt[m] - 1, reduction="none")).sum() / m.sum().clamp_min(1)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
        if epoch in EPOCHS:
            result[epoch] = score_modes(model, store, inputs, held, versions)
            if states is not None:
                states[epoch] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return result


def run_config(cfg, store, y, groups, fit, held, n_val, versions, keep=None):
    states = [{} for _ in SEEDS] if keep is not None else [None] * len(SEEDS)
    runs = [train(cfg, store, y, groups, fit, held, s, versions, st) for s, st in zip(SEEDS, states)]
    out, info = {}, {}
    for mode in ("clean", "tta"):
        mean = {e: tuple(np.mean([r[e][mode][i] for r in runs], axis=0) for i in (0, 1)) for e in EPOCHS}
        hits = {e: int((decide(*mean[e])[:n_val] == y[held[:n_val]]).sum()) for e in EPOCHS}
        best = max(EPOCHS, key=lambda e: hits[e])
        out[mode], info[mode] = mean[best], {"epoch": best, "val_hits": hits}
    if keep is not None:
        best = info["clean"]["epoch"]
        torch.save({"inputs": cfg["inputs"], "options": {k: v for k, v in cfg.items() if k != "inputs"},
                    "widths": widths(store, cfg["inputs"]), "epoch": best, "seeds": SEEDS,
                    "states": [st[best] for st in states]}, keep)
    return out, info


def load_store(keys, field, lang, native, versions):
    store = {}
    for key in keys:
        source, name = key.split("/")
        folder = {"field": field, "lang": lang, "native": native}[source]
        arrays = [np.load(folder / f"v{v}-{name}.npy", mmap_mode="r") for v in range(versions)]
        store[key] = torch.stack([torch.from_numpy(np.ascontiguousarray(a)).half() for a in arrays]).cuda()
    return store


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "previous", "conch-cache", "field-tokens", "lang-tokens", "native", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--configs", required=True)
    p.add_argument("--splits", default="0-9")
    p.add_argument("--versions", type=int, default=5)
    p.add_argument("--save-heads", type=int, default=-1, help="split whose clean-mode heads are saved")
    args = p.parse_args()
    configs = args.configs.split(",")
    a, b = map(int, args.splits.split("-"))
    start = time.time()
    rows, y, groups, _ = load_inputs(args)
    ids, subtypes = rows.case_id_raw.to_numpy(), rows.subtype_code.to_numpy()
    keys = sorted({k for c in configs for _, k, _, _ in CONFIGS[c]["inputs"]})
    store = load_store(keys, args.field_tokens, args.lang_tokens, args.native, args.versions)
    print("loaded", keys, round(time.time() - start), "s", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for split in range(a, b + 1):
        target = args.output / f"lang-{split}.npz"
        if target.exists():
            raise FileExistsError(target)
        with np.load(args.previous / f"outputs/results/split_{split}.npz", allow_pickle=True) as z:
            outer = np.sort(z["test_idx"])
        fit = np.setdiff1d(np.arange(len(y)), outer)
        val, test = patient_halves(ids, subtypes, outer, split)
        if set(ids[fit]) & set(ids[outer]) or set(ids[val]) & set(ids[test]):
            raise ValueError("Patient overlap")
        held = np.concatenate([val, test])
        arrays = {"fit": fit, "held": held, "n_val": len(val), "y5": y[held], "patient": ids[held].astype(str)}
        info = {}
        for name in configs:
            keep = args.output / f"heads-{name}-split{split}.pt" if split == args.save_heads else None
            modes, info[name] = run_config(CONFIGS[name], store, y, groups, fit, held, len(val), args.versions, keep)
            for mode, (pm, ps) in modes.items():
                if not (np.isfinite(pm).all() and np.isfinite(ps).all()):
                    raise ValueError("Invalid predictions " + name)
                arrays[f"{name}-{mode}__pm"], arrays[f"{name}-{mode}__ps"] = pm, ps
            v = info[name]["tta"]
            print(split, name, "val five tta", round(100 * v["val_hits"][v["epoch"]] / len(val), 2), "epoch", v["epoch"],
                  round(time.time() - start), "s", flush=True)
        np.savez_compressed(target, **arrays)
        target.with_suffix(".json").write_text(json.dumps({"info": info, "configs": {c: str(CONFIGS[c]) for c in configs}}))


if __name__ == "__main__":
    main()
