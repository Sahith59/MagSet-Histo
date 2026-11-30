"""Recover the four published H1 folds and verify the saved answers from raw development fields."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from magset.image_hybrid import linked_groups
from magset.native_fields import CONCH_SHA256, UNI_SHA256, FieldReaders, digest
from magset.native_hybrid import NativeHybrid, decisions
from scripts.run_breakhis_image_hybrid import LABELS, MANIFEST_SHA256, load_cache


GOLD = {
    "predictions.npz": "974cbf353703ba635868674081b75ccbca0be3663aab86462f808cbfd1afe723",
    "roles.json": "bbcd2e3b32006ce4d644e171700515f0fe236e0d0c9fa3901e94e04f642086a7",
}
CACHE_DIGESTS = {
    "uni": "273ac8dac4804c4b7627cdc48f3336786bbd568192a04eb2d046ee6aea7f4f71",
    "conch": "3dea6b8ee23dc5be72e52c276c77814d2a902cc0f51c2293ddae17e79dd53ace",
}


def source_data(args):
    if digest(args.manifest) != MANIFEST_SHA256:
        raise ValueError("The registered manifest changed")
    for filename, expected in GOLD.items():
        if digest(args.gold / filename) != expected:
            raise ValueError(f"Archived {filename} changed")
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    roles = json.loads((args.gold / "roles.json").read_text())
    with np.load(args.gold / "predictions.npz", allow_pickle=False) as data:
        keys = ("idx", "fold", "y5", "native_h1__pm", "native_h1__ps", "native_h1__theta")
        gold = {key: data[key] for key in keys}
    idx = gold["idx"]
    eligible = np.unique(idx)
    if len(eligible) != len(idx) or len(eligible) != 5111 or len(roles) != 4:
        raise ValueError("Unexpected development population")
    labels = rows.subtype_code.map(LABELS).to_numpy()
    np.testing.assert_array_equal(labels[idx], gold["y5"])
    np.testing.assert_array_equal(gold["native_h1__theta"], np.full(len(idx), .5))
    for fold, role in enumerate(roles):
        held = idx[gold["fold"] == fold]
        if (role["split"], role["fold"]) != (0, fold):
            raise ValueError("Unexpected role")
        np.testing.assert_array_equal(held, role["eval_idx"])
        np.testing.assert_array_equal(np.setdiff1d(eligible, held), role["train_idx"])
    return rows, roles, gold, eligible


def audit_batches(eligible, size):
    """Preserve original batch sizes/positions. Fill excluded positions with an eligible image."""
    batches, positions = [], []
    for start in range(0, size, 32):
        length = min(32, size - start)
        indices = eligible[(eligible >= start) & (eligible < start + length)]
        if len(indices):
            pos = indices - start
            batch = np.full(length, indices[0], dtype=int)
            batch[pos] = indices
            batches.append(batch.tolist())
            positions.append(pos)
    return batches, positions


def extract(args):
    import torch

    rows, _, _, eligible = source_data(args)
    paths = [args.raw_root / relative for relative in rows.relative_path]
    if args.single_all:
        batches = [[int(idx)] for idx in eligible]
        positions = [[0]] * len(eligible)
    else:
        batches, positions = audit_batches(eligible, len(rows))
    readers = FieldReaders(args.uni_weights, args.conch_weights)
    output = {key: [] for key in readers.models}
    print("Reading", len(eligible), "development fields on", torch.cuda.get_device_name(0), flush=True)
    for batch, pos in zip(readers.encode_batches(paths, workers=4, batch_sampler=batches), positions, strict=True):
        for name, features in batch.items():
            output[name].append(features[pos])
    matrices = {name: np.concatenate(blocks) for name, blocks in output.items()}
    if any(len(values) != len(eligible) for values in matrices.values()):
        raise ValueError("Incomplete raw replay")
    # Compare realistic singleton serving against a single item from each of the original batch shapes.
    y = rows.subtype_code.map(LABELS).to_numpy()
    example_idx = [eligible[np.flatnonzero(y[eligible] == label)[0]] for label in range(5)]
    examples = {key: [] for key in readers.models}
    if args.single_all:
        examples = {name: [array[np.searchsorted(eligible, example_idx)]] for name, array in matrices.items()}
    else:
        for batch in readers.encode_batches([paths[i] for i in example_idx], batch_size=1):
            for name, features in batch.items():
                examples[name].append(features)
    with args.output.with_suffix(".partial").open("wb") as stream:
        np.savez(stream, idx=eligible, single_idx=example_idx, **matrices,
                 **{"single_" + k: np.concatenate(v) for k, v in examples.items()},
                 gpu=torch.cuda.get_device_name(0), job=os.environ.get("SLURM_JOB_ID", "local"),
                 batch_mode="individual" if args.single_all else "canonical")
    args.output.with_suffix(".partial").replace(args.output)


def compare(gold_pm, gold_ps, pm, ps):
    a, b = decisions(gold_pm, gold_ps)
    c, d = decisions(pm, ps)
    return {"rows": len(a), "gate_changes": int(np.count_nonzero(a != c)),
            "final_changes": int(np.count_nonzero(b != d)),
            "conditional_type_changes": int(np.count_nonzero(gold_ps.argmax(1) != ps.argmax(1))),
            "max_gate_delta": float(np.max(np.abs(pm - gold_pm))),
            "max_type_delta": float(np.max(np.abs(ps - gold_ps)))}


def recover(args):
    rows, roles, gold, eligible = source_data(args)
    paths = rows.relative_path.to_numpy(dtype=str)
    embeddings = {}
    for name, cache in (("uni", args.uni_cache), ("conch", args.conch_cache)):
        if digest(cache) != CACHE_DIGESTS[name]:
            raise ValueError(f"Original {name} feature cache changed")
        embeddings[name] = load_cache(cache, paths)
    with np.load(args.conch_cache, allow_pickle=False) as cache:
        groups = linked_groups(rows.patient_group_conservative.to_numpy(), cache["pixels"])
    y = rows.subtype_code.map(LABELS).to_numpy()
    zoom = rows.magnification.to_numpy()
    success = {}
    training = {"manifest_sha256": MANIFEST_SHA256, "roles_sha256": GOLD["roles.json"],
                "cache_sha256": CACHE_DIGESTS, "encoder_sha256": {"uni": UNI_SHA256, "conch": CONCH_SHA256}}
    if len(np.unique(groups[eligible])) != 47:
        raise ValueError("Unexpected development group count")
    for fold, role in enumerate(roles + [{"train_idx": eligible}]):
        train = np.asarray(role["train_idx"])
        is_fold = fold < len(roles)
        name = f"fold-{fold}" if is_fold else "development-refit"
        metadata = {**training, "role": name, "train_fields": len(train),
                    "train_groups": int(len(np.unique(groups[train])))}
        checkpoint = args.output / (name + ".joblib")
        model = NativeHybrid.fit(embeddings["uni"][train], embeddings["conch"][train],
                                 y[train], groups[train], zoom[train], metadata)
        model.save(checkpoint)
        reloaded = NativeHybrid.load(checkpoint)
        record = {"sha256": digest(checkpoint), **metadata}
        if is_fold:
            held = np.asarray(role["eval_idx"])
            if np.intersect1d(groups[train], groups[held]).size:
                raise ValueError("A linked group crossed a fitting/evaluation boundary")
            pm, ps = reloaded.predict(embeddings["uni"][held], embeddings["conch"][held])
            idx = gold["fold"] == fold
            record["cached_replay"] = compare(gold["native_h1__pm"][idx], gold["native_h1__ps"][idx], pm, ps)
            np.testing.assert_allclose(pm, gold["native_h1__pm"][idx], rtol=0, atol=1e-10)
            np.testing.assert_allclose(ps, gold["native_h1__ps"][idx], rtol=0, atol=1e-10)
            if any(record["cached_replay"][key] for key in ("gate_changes", "final_changes", "conditional_type_changes")):
                raise ValueError("Cached decision changed")
        success[name] = record
        print("Rebuilt", name, record.get("cached_replay"), flush=True)
    report = {"models": success, "job": os.environ.get("SLURM_JOB_ID"), "packages": {
        name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib", "timm", "torch", "torchvision")
    }}
    (args.output / "recovery.json").write_text(json.dumps(report, indent=2) + "\n")


def verify(args):
    rows, _, gold, eligible = source_data(args)
    receipts = json.loads((args.checkpoints / "recovery.json").read_text())["models"]
    with np.load(args.uni_cache, allow_pickle=False) as u, np.load(args.conch_cache, allow_pickle=False) as c:
        np.testing.assert_array_equal(u["idx"], eligible)
        np.testing.assert_array_equal(c["idx"], eligible)
        np.testing.assert_array_equal(u["single_idx"], c["single_idx"])
        matrices = {key: (u[key + "uni"], c[key + "conch"]) for key in ("", "single_")}
        sample = u["single_idx"]
        modes = {str(archive["batch_mode"]) if "batch_mode" in archive else "canonical" for archive in (u, c)}
        if len(modes) != 1:
            raise ValueError("Readers were replayed with different batch modes")
        full_mode = "all_individually" if modes == {"individual"} else "canonical_batches"
        readers = {name: {"gpu": str(obj["gpu"]), "job": str(obj["job"])} for name, obj in (("uni", u), ("conch", c))}
    summaries = {}
    for key, (uni, conch) in matrices.items():
        source = eligible if key == "" else np.sort(sample)
        if key:
            order = np.argsort(sample)
            uni, conch = uni[order], conch[order]
        selected = np.isin(gold["idx"], source)
        idx, folds = gold["idx"][selected], gold["fold"][selected]
        pm = np.empty(len(idx))
        ps = np.empty((len(idx), 4))
        for fold in np.unique(folds):
            name = f"fold-{fold}"
            checkpoint = args.checkpoints / (name + ".joblib")
            if digest(checkpoint) != receipts[name]["sha256"]:
                raise ValueError("Recovered model digest changed")
            subset = folds == fold
            pos = np.searchsorted(source, idx[subset])
            np.testing.assert_array_equal(source[pos], idx[subset])
            model = NativeHybrid.load(checkpoint)
            pm[subset], ps[subset] = model.predict(uni[pos], conch[pos])
        audit = compare(gold["native_h1__pm"][selected], gold["native_h1__ps"][selected], pm, ps)
        route, final = decisions(pm, ps)
        y = gold["y5"][selected]
        audit.update(five_correct=int(np.sum(final == y)), binary_correct=int(np.sum(route == (y > 0))),
                     magnifications=sorted(map(int, np.unique(rows.magnification.to_numpy()[idx]))),
                     all_routes_and_labels_match=(audit["gate_changes"] == 0 and audit["final_changes"] == 0))
        summaries[full_mode if key == "" else "one_at_a_time"] = audit
    report = {"readers": readers, "source_sha256": digest(Path(__file__)), "results": summaries}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def check_cli(args):
    """Exercise the real prediction command on neutral filenames and a byte-identical copy."""
    rows, _, _, eligible = source_data(args)
    for row in rows.iloc[eligible].itertuples():
        if digest(args.raw_root / row.relative_path) != row.sha256:
            raise ValueError("A development image differs from the inventory")
    label = rows.subtype_code.map(LABELS).to_numpy()
    examples = [eligible[np.flatnonzero(label[eligible] == i)[0]] for i in range(5)]
    synth_names = [f"field-{i}.png" for i in range(5)] + ["same-pixels.png"]
    selected = examples + [examples[0]]
    checkpoint = args.checkpoints / "development-refit.joblib"
    receipt = json.loads((args.checkpoints / "recovery.json").read_text())["models"]["development-refit"]
    if digest(checkpoint) != receipt["sha256"]:
        raise ValueError("Development checkpoint digest changed")
    if any(digest(getattr(args, k + "_cache")) != expected for k, expected in CACHE_DIGESTS.items()):
        raise ValueError("Reference features changed")
    paths = rows.relative_path.to_numpy(dtype=str)
    reference = NativeHybrid.load(checkpoint)
    pm, ps = reference.predict(load_cache(args.uni_cache, paths)[selected],
                               load_cache(args.conch_cache, paths)[selected])
    with TemporaryDirectory() as temp:
        files = [Path(temp) / name for name in synth_names]
        for i, dest in zip(selected, files):
            shutil.copyfile(args.raw_root / paths[i], dest)
        runner = Path(__file__).with_name("predict_native_hybrid.py")
        command = [sys.executable, str(runner), "--checkpoint", str(checkpoint),
                   "--uni-weights", str(args.uni_weights), "--conch-weights", str(args.conch_weights)]

        def invoke(inputs):
            response = subprocess.run(command + list(map(str, inputs)), check=True, stdout=subprocess.PIPE, text=True)
            predictions = [json.loads(line) for line in response.stdout.splitlines()]
            if [r.pop("file") for r in predictions] != list(map(str, inputs)):
                raise ValueError("Command did not preserve image order")
            return predictions

        records = invoke(files)
        # Keep the pixels and the batch position fixed, changing only the file name.
        names_swapped = [files[-1], *files[1:-1], files[0]]
        if records != invoke(names_swapped):
            raise ValueError("Renaming an image changed its output at the same batch position")
    from magset.native_hybrid import LABELS as class_names
    got_pm = np.asarray([r["probability_malignant"] for r in records])
    got_ps = np.asarray([[r["subtype_probabilities_if_malignant"][name] for name in class_names[1:]] for r in records])
    gate, final = decisions(got_pm, got_ps)
    duplicate = compare(got_pm[:1], got_ps[:1], got_pm[-1:], got_ps[-1:])
    if duplicate["gate_changes"] or duplicate["final_changes"]:
        raise ValueError("A duplicate image changed its decision across batch positions")
    for r, g, f in zip(records, gate, final):
        if (r["binary"], r["five_category"]) != ("malignant" if g else "benign", class_names[f]):
            raise ValueError("User-facing answers disagree with the two-stage probability rule")
    result = {"job": os.environ.get("SLURM_JOB_ID"), "development_png_sha256_checked": len(eligible),
              "different_fields_through_cli": len(examples), "identical_after_renaming": True,
              "all_records_follow_hard_route": True, "checkpoint_sha256": receipt["sha256"],
              "identical_pixels_at_different_batch_positions": duplicate,
              "cached_vs_cli": compare(pm, ps, got_pm, got_ps),
              "source_sha256": {p.name: digest(p) for p in (Path(__file__), runner)}}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("extract", "recover", "verify", "check-cli"):
        sub = modes.add_parser(name)
        for arg in ("manifest", "gold", "output"):
            sub.add_argument("--" + arg, required=True, type=Path)
        if name in ("extract", "check-cli"):
            sub.add_argument("--raw-root", type=Path, required=True)
            for arg in ("uni-weights", "conch-weights"):
                sub.add_argument("--" + arg, type=Path, required=name == "check-cli")
        if name == "extract":
            sub.add_argument("--single-all", action="store_true",
                             help="Forward every development photo individually, as in a single-image request")
        if name != "extract":
            for arg in ("uni-cache", "conch-cache"):
                sub.add_argument("--" + arg, type=Path, required=True)
            if name in ("verify", "check-cli"):
                sub.add_argument("--checkpoints", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "recover":
        args.output.mkdir(parents=True, exist_ok=True)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    {"recover": recover, "verify": verify, "extract": extract, "check-cli": check_cli}[args.mode](args)


if __name__ == "__main__":
    main()
