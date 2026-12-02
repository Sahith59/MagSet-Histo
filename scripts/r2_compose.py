"""R2: build locked composite arms (blends, CONCH text prior, gate threshold) into report-compatible prediction files."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from magset.r2_decide import blend, fuse_prior, zero_shot_subtype


def shift_gate(pm, threshold):
    """Monotone recalibration so that pm >= threshold becomes pm' >= 0.5 (keeps the fixed 0.5 report rule)."""
    if threshold == .5:
        return pm
    return expit(logit(np.clip(pm, 1e-9, 1 - 1e-9)) - logit(threshold))


def compose(recipe, sources, sims, split):
    parts, ref = [], None
    for tag, arm in recipe["members"]:
        with np.load(Path(sources[tag]) / f"lang-{split}.npz") as z:
            if ref is None:
                ref = {k: z[k] for k in ("held", "n_val", "y5", "patient")}
            elif not np.array_equal(ref["held"], z["held"]):
                raise ValueError("Row order differs between members")
            parts.append((z[arm + "__pm"], z[arm + "__ps"]))
    pm, ps = blend(parts, recipe.get("weights"))
    prior = recipe.get("prior")
    if prior:
        versions = sims[prior["sims"]][:prior.get("versions")]
        ps = fuse_prior(ps, zero_shot_subtype(versions[:, ref["held"]], float(sims["scale"])), prior["weight"])
    return ref, shift_gate(pm, recipe.get("threshold", .5)), ps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipes", type=Path, required=True)
    p.add_argument("--sources", nargs="+", required=True, help="tag=folder")
    p.add_argument("--sims", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--splits", type=int, nargs="+", default=list(range(10)))
    args = p.parse_args()
    recipes = json.loads(args.recipes.read_text())
    sources = dict(s.split("=", 1) for s in args.sources)
    sims = dict(np.load(args.sims)) if args.sims else {}
    args.output.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        arrays = {}
        for name, recipe in recipes.items():
            ref, pm, ps = compose(recipe, sources, sims, split)
            arrays.update({k: v for k, v in ref.items()})
            arrays[name + "__pm"], arrays[name + "__ps"] = pm, ps
        np.savez_compressed(args.output / f"lang-{split}.npz", **arrays)
    (args.output / "recipes.json").write_text(json.dumps(recipes, indent=1))


if __name__ == "__main__":
    main()
