"""Deletion test for the research app's Grad-CAM maps, run through the app's own predict().

For each photo and method, blur the grid cells the served map ranks highest (MoRF), lowest (LeRF) or at random, then
re-score the photo. A faithful map lowers the probability of the explained answer fastest under MoRF and slowest under
LeRF; a map no better than random sits on the random curve.

  PYTHONPATH=app/api:. app/api/.venv/bin/python scripts/check_heatmap_faithfulness.py \
      --bundle uni2h-conch-lang --images <folder of BreakHis PNGs> --rows <private.json> --summary <aggregate.json>

--rows names source photos, so keep it in private storage. --summary holds aggregate means only.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import ImageFilter
import torch

from breakhis_api.bundles import discover, load_class, resolve_weights
from breakhis_api.config import Settings
from breakhis_api.imaging import decode_image
from breakhis_api.inference import SUBTYPES, cam_box, predict
from breakhis_api.registry import resolve_device

FRACTIONS = (0.1, 0.25, 0.5)
BLUR_RADIUS = 12
RANDOM_ORDERS = 2
BATCH = 12
METHODS = ("gradcam", "gradcam++")


def load(folder_name):
    settings = Settings.from_env()
    candidates, _ = discover(settings.bundle_dirs)
    spec = next(s for specs in candidates.values() for s in specs if s.folder.name == folder_name)
    uni = resolve_weights(settings.uni_weights, spec.encoders["uni2h"], "UNI2-h")
    conch = resolve_weights(settings.conch_weights, spec.encoders["conch"], "CONCH") if spec.encoders.get("conch") else None
    return load_class(spec)(spec.folder, uni, conch, resolve_device("auto")), spec


def photos(folder, per_class, seed):
    groups = defaultdict(list)
    for path in sorted({p.name: p for p in Path(folder).rglob("*.png")}.values()):
        label = "benign" if path.name.startswith("SOB_B") else path.name.split("_")[2].split("-")[0]
        groups[label].append(path)
    rng = random.Random(seed)
    chosen = []
    for label in sorted(groups):
        paths = groups[label][:]
        rng.shuffle(paths)
        chosen += [(path, label) for path in paths[:per_class]]
    return chosen


def cells(bundle, size, grid_shape):
    x0, y0, x1, y1 = cam_box(bundle, size, size)
    rows, cols = grid_shape
    xs, ys = np.linspace(x0, x1, cols + 1), np.linspace(y0, y1, rows + 1)
    return [(round(xs[c]), round(ys[r]), round(xs[c + 1]), round(ys[r + 1])) for r in range(rows) for c in range(cols)]


def blurred_copy(photo, blurred, boxes, chosen):
    out = photo.copy()
    for i in chosen:
        out.paste(blurred.crop(boxes[i]), boxes[i][:2])
    return out


@torch.inference_mode()
def scores(bundle, images):
    gates, subs = [], []
    for start in range(0, len(images), BATCH):
        batch = [bundle.preprocess(image) for image in images[start:start + BATCH]]
        gate, sub = bundle.forward({k: torch.cat([b[k] for b in batch]) for k in batch[0]})
        gates.append(gate.exp().float().cpu())
        subs.append(torch.softmax(sub.float(), 1).cpu())
    return torch.cat(gates).numpy(), torch.cat(subs).numpy()


def check_photo(bundle, spec, path, label, index):
    data = path.read_bytes()
    photo = decode_image(data).rgb
    blurred = photo.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    orders, answer, grid_shape = {}, None, None
    for method in METHODS:
        result = predict(bundle, spec, spec.id, decode_image(data), path.name, explain=True, method=method)
        answer = (result["step1"]["label"], result["step2"]["probabilities"])
        for step, heatmap in zip(("step1", "step2"), result["heatmaps"]):
            grid = np.asarray(heatmap["raw"], dtype=np.float64)
            grid_shape = grid.shape
            orders[(method, step, "morf")] = np.argsort(-grid.reshape(-1), kind="stable")
            orders[(method, step, "lerf")] = np.argsort(grid.reshape(-1), kind="stable")
    boxes = cells(bundle, photo.size, grid_shape)
    rng = np.random.default_rng(index)
    for r in range(RANDOM_ORDERS):
        permutation = rng.permutation(len(boxes))
        for step in ("step1", "step2"):
            orders[(f"random{r}", step, "morf")] = permutation
    ks = [round(f * len(boxes)) for f in FRACTIONS]
    images, keys = [photo], []
    for key, order in orders.items():
        for k in ks:
            images.append(blurred_copy(photo, blurred, boxes, order[:k]))
            keys.append((*key, k))
    gates, subs = scores(bundle, images)
    step1 = 1 if answer[0] == "malignant" else 0
    top = int(np.argmax([answer[1][s] for s in SUBTYPES]))
    base = {"step1": float(gates[0, step1]), "step2": float(subs[0, top])}
    rows = []
    for (method, step, direction, k), g, s in zip(keys, gates[1:], subs[1:]):
        value = g[step1] if step == "step1" else s[top]
        rows.append({"photo": path.name, "label": label, "answer": answer[0], "method": method, "step": step,
                     "direction": direction, "k": k, "base": base[step], "drop": float(base[step] - value)})
    return rows


def summarize(rows):
    table = defaultdict(list)
    for row in rows:
        method = "random" if row["method"].startswith("random") else row["method"]
        table[(row["step"], method, row["direction"], row["k"])].append(row["drop"])
    return {"photos": len({row["photo"] for row in rows}), "fractions": FRACTIONS, "blur_radius": BLUR_RADIUS,
            "mean_drop": [{"step": step, "method": method, "order": direction, "cells_blurred": k,
                           "mean_probability_drop": round(float(np.mean(v)), 4), "n": len(v)}
                          for (step, method, direction, k), v in sorted(table.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bundle", default="uni2h-conch-lang")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    bundle, spec = load(args.bundle)
    rows = []
    for index, (path, label) in enumerate(photos(args.images, args.per_class, args.seed)):
        rows += check_photo(bundle, spec, path, label, index)
        print(f"{index + 1:3d} {label:9s} done", flush=True)
    args.rows.write_text(json.dumps(rows))
    args.summary.write_text(json.dumps({"bundle": args.bundle, **summarize(rows)}, indent=1) + "\n")


if __name__ == "__main__":
    main()
