"""Check that raw-pixel predictions of the installed bundles match the cached-feature path.

Loads each bundle exactly as the server does (discover, verify weights, instantiate), runs a few BreakHis
photos from raw pixels, and compares encoder features and probabilities with the heads applied to the
cached features that the bundles were fit on. Optionally copies the sampled photos to a private folder.

python app/api/tools/verify_interim.py --manifest M (--raw-root DIR | --samples-in .local/app-samples) \
    --uni-cache uni2.npz --conch-cache conch_native.npz [--samples-out .local/app-samples] [--per-class 2]
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from breakhis_api.bundles import discover, resolve_weights  # noqa: E402
from breakhis_api.config import Settings  # noqa: E402
from breakhis_api.registry import ModelRegistry  # noqa: E402
from tools.fit_interim import LABELS, load_cache  # noqa: E402

FIVE = ("benign", "ductal", "lobular", "mucinous", "papillary")


def sample_rows(rows, y5, per_class):
    order = np.array([sha256(p.encode()).hexdigest() for p in rows.relative_path])
    chosen = []
    for label in range(5):
        members = np.flatnonzero(y5 == label)
        chosen += members[np.argsort(order[members])][:per_class].tolist()
    return np.asarray(chosen)


def probabilities(gate, subtype):
    return (torch.softmax(gate.detach().cpu().double(), 1)[:, 1].numpy(),
            torch.softmax(subtype.detach().cpu().double(), 1).numpy())


def cosine(a, b):
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("manifest", "uni-cache", "conch-cache"):
        parser.add_argument("--" + key, required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-root", type=Path, help="BreakHis root holding the manifest's relative paths")
    source.add_argument("--samples-in", type=Path, help="Folder written by --samples-out (hashes are checked)")
    parser.add_argument("--samples-out", type=Path)
    parser.add_argument("--per-class", type=int, default=2)
    args = parser.parse_args()

    settings = Settings.from_env()
    registry = ModelRegistry(settings)
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    paths = rows.relative_path.to_numpy(dtype=str)
    y5 = rows.subtype_code.map(LABELS).to_numpy(np.int64)
    cache = {"uni": load_cache(args.uni_cache, paths), "conch": load_cache(args.conch_cache, paths)}
    picked = sample_rows(rows, y5, args.per_class)

    def photo_path(number, index):
        if args.raw_root is not None:
            return args.raw_root / paths[index]
        path = args.samples_in / f"sample-{number:02d}.png"
        if sha256(path.read_bytes()).hexdigest() != rows.sha256[index]:
            raise ValueError(f"{path.name} is not the expected BreakHis photo")
        return path
    candidates, _ = discover(settings.bundle_dirs)
    report = {"device": registry.device, "uni_weights": None, "photos": len(picked), "models": {}}
    for model_id, specs in candidates.items():
        interim = [s for s in specs if s.is_interim]
        if not interim:
            continue
        spec = interim[0]
        report["uni_weights"] = resolve_weights(settings.uni_weights, spec.encoders["uni2h"], "UNI2-h").name
        started = time.perf_counter()
        bundle = registry._instantiate(spec)
        loaded = time.perf_counter() - started
        raw_pm, raw_ps, cached_pm, cached_ps, cos_u, cos_c = [], [], [], [], [], []
        for number, index in enumerate(picked, 1):
            with Image.open(photo_path(number, index)) as source:
                rgb = source.convert("RGB")
            with torch.inference_mode():
                uni, conch = bundle.features(bundle.preprocess(rgb))
                pm, ps = probabilities(*bundle.logits_from_features(uni, conch))
                device = uni.device
                ref_u = torch.as_tensor(cache["uni"][index][None], device=device)
                ref_c = torch.as_tensor(cache["conch"][index][None], device=device) if conch is not None else None
                cpm, cps = probabilities(*bundle.logits_from_features(ref_u, ref_c))
            raw_pm.append(pm[0]), raw_ps.append(ps[0]), cached_pm.append(cpm[0]), cached_ps.append(cps[0])
            cos_u.append(cosine(uni[0].cpu().double().numpy(), cache["uni"][index].astype(np.float64)))
            if conch is not None:
                cos_c.append(cosine(conch[0].cpu().double().numpy(), cache["conch"][index].astype(np.float64)))
        raw_pm, raw_ps, cached_pm, cached_ps = map(np.asarray, (raw_pm, raw_ps, cached_pm, cached_ps))
        final = lambda pm, ps: np.where(pm >= spec.threshold, ps.argmax(1) + 1, 0)  # noqa: E731
        report["models"][model_id] = {
            "bundle": spec.folder.name, "load_seconds": round(loaded, 1),
            "max_p_malignant_delta": float(np.abs(raw_pm - cached_pm).max()),
            "max_subtype_probability_delta": float(np.abs(raw_ps - cached_ps).max()),
            "five_category_changes": int((final(raw_pm, raw_ps) != final(cached_pm, cached_ps)).sum()),
            "min_feature_cosine_uni": min(cos_u), "min_feature_cosine_conch": min(cos_c) if cos_c else None,
            "raw_final": [FIVE[k] for k in final(raw_pm, raw_ps)],
            "true_label": [FIVE[k] for k in y5[picked]],
        }
    if args.samples_out is not None and args.raw_root is not None:
        args.samples_out.mkdir(parents=True, exist_ok=True)
        listing = []
        for number, index in enumerate(picked, 1):
            name = f"sample-{number:02d}.png"
            shutil.copyfile(args.raw_root / paths[index], args.samples_out / name)
            listing.append({"file": name, "label": FIVE[y5[index]], "magnification": int(rows.magnification[index])})
        (args.samples_out / "samples.json").write_text(json.dumps(listing, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
