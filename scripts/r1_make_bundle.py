"""Write a breakhis-app-bundle-v1 folder from one saved R1 trainable state (see app/CONTRACT.md)."""
import argparse
import json
from pathlib import Path
import shutil

import torch

from magset.native_fields import CONCH_SHA256, UNI_SHA256
from magset.r1_adapt import RECIPES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--recipe", choices=sorted(RECIPES), required=True)
    p.add_argument("--arch", choices=("uni", "concat"), required=True)
    p.add_argument("--card", type=Path, required=True, help="JSON with the model-card fields")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=.5)
    args = p.parse_args()
    state = torch.load(args.state, map_location="cpu", weights_only=True)
    if not state or not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Empty or non-finite state")
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.state, args.out / "trainable.pt")
    bundle_id = "uni2h" if args.arch == "uni" else "uni2h-conch"
    config = {"format": "breakhis-app-bundle-v1", "id": bundle_id, "python": "magset.r1_bundle:Bundle",
              "encoders": {"uni2h": UNI_SHA256, "conch": CONCH_SHA256 if args.arch == "concat" else None},
              "threshold": args.threshold, "card": json.loads(args.card.read_text()),
              "r1": {"recipe": RECIPES[args.recipe], "recipe_name": args.recipe, "state": "trainable.pt",
                     "source_state": args.state.name, "tensors": len(state),
                     "parameters": int(sum(v.numel() for v in state.values()))}}
    (args.out / "bundle.json").write_text(json.dumps(config, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
