"""Replay the four registered joint hybrids on a fixed stratified sample of held development PNGs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from magset.native_fields import FieldReaders, digest
from magset.native_hybrid import decisions
from scripts.predict_rapid_hybrid import METHODS, encode_one_batch, load_scorer, texture_blocks
from scripts.run_breakhis_image_hybrid import LABELS, MANIFEST_SHA256


def check(args):
    decision = json.loads((args.root / "verified/decision.json").read_text())
    if not decision["accepted"] or digest(args.manifest) != MANIFEST_SHA256:
        raise ValueError("Unverified development evidence or unexpected inventory")
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    readers = FieldReaders(args.uni_weights, args.conch_weights)
    summary = {name: {"gate_changes": 0, "conditional_changes": 0, "five_changes": 0,
                      "max_gate_delta": 0., "max_subtype_delta": 0.} for name in METHODS}
    supports = np.zeros((5, 4), dtype=int)
    sample_ids = []
    for evidence in decision["fold_evidence"]:
        fold = evidence["fold"]
        folder = args.root / f"fold-{fold}"
        if digest(folder / "fit.json") != evidence["fit_sha256"] or digest(folder / "predictions.npz") != evidence["predictions_sha256"]:
            raise ValueError("Fold predictions or fitted models changed after verification")
        with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
            idx = saved["idx"]
            held = rows.iloc[idx].copy()
            held["five"] = held.subtype_code.map(LABELS)
            held["hash_order"] = [sha256(p.encode()).hexdigest() for p in held.relative_path]
            selected = held.sort_values("hash_order").drop_duplicates(["five", "magnification"])
            sample_ids.extend(map(int, selected.index))
            pos = pd.Index(idx).get_indexer(selected.index)
            for label, mag in zip(selected.five, selected.magnification):
                supports[label, (40, 100, 200, 400).index(mag)] += 1
            with TemporaryDirectory() as temp:
                names = []
                for n, item in enumerate(selected.itertuples()):
                    neutral = Path(temp) / f"photo-{n}.png"
                    shutil.copyfile(args.raw_root / item.relative_path, neutral)
                    if digest(neutral) != item.sha256:
                        raise ValueError("Unexpected source pixels")
                    names.append(neutral)
                center = encode_one_batch(readers, names)
                geometry = texture_blocks(readers, names)
            for name in METHODS:
                scorer = load_scorer(args.native_models / f"fold-{fold}.joblib", requested=name, fit_dir=folder)
                pm, ps = scorer.predict(center, geometry if name == "texture_svm_joint" else None)
                golden_pm, golden_ps = saved[name + "__pm"][pos], saved[name + "__ps"][pos]
                gate, five = decisions(pm, ps)
                golden_gate, golden_five = decisions(golden_pm, golden_ps)
                audit = summary[name]
                audit["gate_changes"] += int(np.sum(gate != golden_gate))
                audit["conditional_changes"] += int(np.sum(ps.argmax(1) != golden_ps.argmax(1)))
                audit["five_changes"] += int(np.sum(five != golden_five))
                audit["max_gate_delta"] = max(audit["max_gate_delta"], float(np.max(np.abs(pm - golden_pm))))
                audit["max_subtype_delta"] = max(audit["max_subtype_delta"], float(np.max(np.abs(ps - golden_ps))))
    if len(sample_ids) != len(set(sample_ids)) or not (supports > 0).all() or len(sample_ids) != 72:
        raise ValueError("Unexpected sample from the four locked roles")
    return {"fields": len(sample_ids), "per_class_and_zoom": supports.tolist(), "job": os.environ.get("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name(0), "source_sha256": digest(Path(__file__)),
            "sample_indices_sha256": sha256(np.asarray(sample_ids, dtype="<i8").tobytes()).hexdigest(),
            "joint_methods": summary,
            "all_emitted_labels_reproduced": all(r["gate_changes"] == r["five_changes"] == 0 for r in summary.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "raw-root", "native-models", "manifest", "uni-weights", "conch-weights", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    audit = check(args)
    args.output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)
