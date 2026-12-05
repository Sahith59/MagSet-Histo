"""R2: assemble an app bundle (bundle.json + heads.pt) from saved split heads, then verify it from raw pixels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from magset.native_fields import CONCH_SHA256, UNI_SHA256


def build(args):
    members = [torch.load(p, map_location="cpu", weights_only=True) for p in args.heads]
    spec = {"members": members, "prior": None}
    if args.prior_weight:
        text = np.load(args.text)
        spec["prior"] = {"weight": args.prior_weight, "scale": float(text["scale"]),
                         "protos": torch.from_numpy(text[f"proto_{args.prior_set}"].astype(np.float32)), "set": args.prior_set}
    card = json.loads(args.card.read_text())
    needs_conch = spec["prior"] is not None or any(
        k.startswith(("field/conch", "lang/conch")) or k == "native/tile_conch" for m in members for _, k, _, _ in m["inputs"])
    meta = {"format": "breakhis-app-bundle-v1", "id": args.id, "python": "magset.r2_bundle:Bundle",
            "encoders": {"uni2h": UNI_SHA256, "conch": CONCH_SHA256 if needs_conch else None},
            "threshold": .5, "card": card,
            "cam": {"layout": "B, h*w, 1536 patch tokens entering the last UNI2-h block, row-major, prefix removed"}}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(spec, args.out / "heads.pt")
    (args.out / "bundle.json").write_text(json.dumps(meta, indent=1))
    print("wrote", args.out)


def probabilities(bundle, inputs):
    gate, sub = bundle.forward(inputs)
    return gate.softmax(1)[:, 1].double().cpu().numpy(), sub.softmax(1).double().cpu().numpy()


@torch.enable_grad()
def backend(bundle, image):
    """Grad-CAM and Grad-CAM++ exactly as app/api/breakhis_api/inference.py computes them (grad mode on, as in the
    server's worker threads, so the target logits are indexed on the graph)."""
    from breakhis_api.cam import explain_target, record_tokens
    layers = bundle.cam_layers()
    out = {}
    for method in ("gradcam", "gradcam++"):
        inputs = bundle.preprocess(image)
        with torch.enable_grad(), record_tokens(layers) as captured:
            gate, sub = bundle.forward(inputs)
        top = int(sub[0].argmax())
        for target, logit in (("malignant", gate[0, 1]), ("subtype", sub[0, top])):
            grid = explain_target(logit, captured, layers, method)
            out[f"{method}/{target}"] = None if grid is None else {
                "shape": list(grid.shape), "finite": bool(np.isfinite(grid).all()), "max": float(grid.max()),
                "spread": float(grid.std())}
    return out


@torch.no_grad()
def verify(args):
    """Load the bundle the way the app backend does, score held-out photos of the bundle's split from raw PNGs,
    compare with the saved clean predictions, check batch invariance and both Grad-CAM methods."""
    import sys
    import time
    import pandas as pd
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/api"))
    from breakhis_api.bundles import load_class, read_spec
    from breakhis_api.registry import smoke_check
    spec = read_spec(args.out)
    bundle = load_class(spec)(args.out, args.uni_weights, args.conch_weights if spec.encoders["conch"] else None, "cuda")
    smoke_check(bundle)
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    with np.load(args.predictions) as z:
        held, n_val = z["held"], int(z["n_val"])
        pm, ps = z[args.arm + "__pm"], z[args.arm + "__ps"]
    pick = np.random.default_rng(0).choice(len(held), min(args.count, len(held)), replace=False)
    report, started = [], time.time()
    for i in pick:
        with Image.open(args.raw_root / rows.relative_path[held[i]]) as image:
            g, s = probabilities(bundle, bundle.preprocess(image))
        same = (g[0] >= .5) == (pm[i] >= .5) and (g[0] < .5 or s[0].argmax() == ps[i].argmax())
        report.append({"row": int(held[i]), "role": "val" if i < n_val else "test", "pm_bundle": float(g[0]),
                       "pm_saved": float(pm[i]), "ps_maxdiff": float(np.abs(s[0] - ps[i]).max()), "same_decision": bool(same)})
    seconds = (time.time() - started) / len(pick)
    images = []
    for i in pick[:2]:
        with Image.open(args.raw_root / rows.relative_path[held[i]]) as image:
            images.append(image.convert("RGB"))
    singles = [probabilities(bundle, bundle.preprocess(im)) for im in images]
    parts = [bundle.preprocess(im) for im in images]
    pair = probabilities(bundle, {k: torch.cat([p[k] for p in parts]) for k in parts[0]})
    batch_diff = max(max(abs(pair[0][j] - singles[j][0][0]), np.abs(pair[1][j] - singles[j][1][0]).max()) for j in range(2))
    frame = pd.DataFrame(report)
    out = {"bundle": spec.id, "arm": args.arm, "photos": len(frame), "agree": int(frame.same_decision.sum()),
           "agree_by_role": {role: [int(g.sum()), int(len(g))] for role, g in frame.groupby("role").same_decision},
           "max_pm_diff": float((frame.pm_bundle - frame.pm_saved).abs().max()),
           "max_ps_diff": float(frame.ps_maxdiff.max()), "batch_vs_single_max_diff": float(batch_diff),
           "seconds_per_photo_gpu": round(seconds, 3), "cam": backend(bundle, images[0]),
           "cam_box_700x460": list(bundle.cam_box(700, 460)), "rows": report}
    (args.out / "verification.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--id", choices=("uni2h", "uni2h-conch"))
    p.add_argument("--heads", type=Path, nargs="*", default=[])
    p.add_argument("--card", type=Path)
    p.add_argument("--text", type=Path)
    p.add_argument("--prior-set", default="names")
    p.add_argument("--prior-weight", type=float, default=0.)
    p.add_argument("--verify", action="store_true")
    for name in ("manifest", "raw-root", "uni-weights", "conch-weights", "predictions"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--arm")
    p.add_argument("--count", type=int, default=24)
    args = p.parse_args()
    verify(args) if args.verify else build(args)


if __name__ == "__main__":
    main()
