"""Load an R1 app bundle with the real encoders, run single photos and Grad-CAM gradients, and compare
its probabilities with the training job's saved clean predictions for the same validation photos."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch

from magset.r1_bundle import Bundle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "predictions", "manifest", "fields", "raw-root", "uni-weights", "conch-weights"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--photos", type=int, default=6)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tick = time.time()
    bundle = Bundle(args.bundle, args.uni_weights, args.conch_weights, device)
    load_s = time.time() - tick
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    with np.load(args.predictions) as z:
        held, n_val = z["held"], int(z["n_val"])
        pm_saved, ps_saved = z[args.arm + "__pm"], z[args.arm + "__ps"]
    picks = np.linspace(0, n_val - 1, args.photos).astype(int)
    report = {"device": device, "load_s": round(load_s, 1), "photos": [], "arm": args.arm}
    for row in picks:
        index = int(held[row])
        with Image.open(args.raw_root / rows.relative_path[index]) as image:
            inputs = bundle.preprocess(image)
        captured = {}
        hooks = [module.register_forward_hook(lambda m, i, o, n=name: captured.__setitem__(n, o))
                 for name, (module, _) in bundle.cam_layers().items()]
        gate, subtype = bundle.forward(inputs)
        for hook in hooks:
            hook.remove()
        if gate.shape != (1, 2) or subtype.shape != (1, 4):
            raise ValueError(f"Unexpected output shapes {gate.shape} {subtype.shape}")
        grads = torch.autograd.grad(gate[0, 1], list(captured.values()))
        cams = {}
        for (name, tokens), grad in zip(captured.items(), grads):
            h, w = bundle.cam_layers()[name][1]
            if tokens.shape[:2] != (1, h * w) or not torch.isfinite(grad).all() or grad.abs().sum() == 0:
                raise ValueError(f"Grad-CAM layer {name} is not usable: {tuple(tokens.shape)}")
            weights = grad.mean(1, keepdim=True)
            cam = torch.relu((weights * tokens).sum(-1)).reshape(h, w)
            cams[name] = [h, w, float(cam.max())]
        pm = float(gate.softmax(1)[0, 1])
        ps = subtype.softmax(1)[0].detach().cpu().numpy()
        report["photos"].append({"index": index, "pm": round(pm, 4), "pm_saved": round(float(pm_saved[row]), 4),
                                 "ps": ps.round(4).tolist(), "ps_saved": ps_saved[row].round(4).tolist(), "cam": cams})
    differences = [abs(r["pm"] - r["pm_saved"]) for r in report["photos"]]
    differences += [float(np.abs(np.subtract(r["ps"], r["ps_saved"])).max()) for r in report["photos"]]
    report["max_abs_probability_difference"] = round(max(differences), 4)
    report["ok"] = report["max_abs_probability_difference"] < .05
    text = json.dumps(report, indent=1)
    (args.bundle / "check.json").write_text(text)
    print(text)
    if not report["ok"]:
        raise SystemExit("Bundle predictions differ from the saved predictions")


if __name__ == "__main__":
    main()
