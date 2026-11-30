"""Fit or serve the optional UNI2-h two-stage SVM control using trusted project artifacts."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from magset import hybrid_svm
from magset.hybrid_svm import KernelHead, fit_svm
from magset.image_hybrid import linked_groups
from magset.native_fields import FieldReaders, UNI_SHA256, digest
from magset.native_hybrid import LABELS, decisions


FORMAT = "breakhis-center-full-uni-control-v1"
ROLE = "optional-development-refit"
DECISION_SHA256 = "1f40e2b4f50c33c82ea1d895866adc46842fa85e880ada6426acec648ccee0c0"
READER_SHA256 = "9bd4cb761d85cd43933c9139b29e2f8f1ca77df97a1b1ecc2f9645cd031f3b63"
WEIGHTS_NAME = "center-full-uni.joblib"


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return expected


def row_hash(indices):
    return sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def score(model, matrix):
    if matrix.ndim != 2 or matrix.shape[1] != 1536 or not np.isfinite(matrix).all():
        raise ValueError("Expected finite UNI2-h field descriptors with width 1536")
    pm, ps = (model[name].predict_scores((matrix,)) for name in ("gate", "subtype"))
    if (pm.shape != (len(matrix),) or ps.shape != (len(matrix), 4) or
            not np.all((pm >= 0) & (pm <= 1)) or not np.all((ps >= 0) & (ps <= 1)) or
            not np.allclose(ps.sum(1), 1, rtol=0, atol=1e-9)):
        raise ValueError("Invalid SVM scores")
    return pm, ps


def load(checkpoint, receipt_path):
    receipt = json.loads(receipt_path.read_text())
    if receipt["format"] != FORMAT or receipt["role"] != ROLE or receipt["decision_sha256"] != DECISION_SHA256:
        raise ValueError("Unexpected control role, project decision or checkpoint format")
    base = Path(hybrid_svm.__file__).resolve().parents[1]
    for name in ("hybrid_svm.py", "image_hybrid.py", "native_fields.py", "native_hybrid.py"):
        checked(base / "magset" / name, receipt["source_sha256"][name])
    checked(checkpoint, receipt["checkpoint_sha256"])
    model = joblib.load(checkpoint)  # Only trusted project joblibs, after digest verification.
    if model["format"] != FORMAT or model["role"] != ROLE:
        raise ValueError("Checkpoint metadata differs from the fit receipt")
    for name, classes in (("gate", [0, 1]), ("subtype", [1, 2, 3, 4])):
        head = model[name]
        if (not isinstance(head, KernelHead) or len(head.normalizers) != 1
                or head.normalizers[0].mean.shape != (1536,) or not np.array_equal(head.estimator.classes_, classes)):
            raise ValueError(f"Invalid {name} head")
    return model


def predict(args):
    receipt = args.receipt or args.checkpoint.with_name("fit.json")
    model = load(args.checkpoint, receipt)
    readers = FieldReaders(uni_weights=args.uni_weights)
    names = iter(args.images)
    for batch in readers.encode_batches(args.images, batch_size=1):
        pm, ps = score(model, batch["uni"])
        gate, final = decisions(pm, ps)
        for binary, five, malignancy, subtype in zip(gate, final, pm, ps):
            print(json.dumps({"file": str(next(names)), "method": "center_full_uni", "role": ROLE,
                              "binary": "malignant" if binary else "benign", "five_category": LABELS[five],
                              "malignancy_score": float(malignancy), "malignancy_score_kind": "uncalibrated_sigmoid_svm_margin",
                              "conditional_subtype_scores": dict(zip(LABELS[1:], map(float, subtype))),
                              "conditional_subtype_score_kind": "uncalibrated_softmax_svm_decision_scores"}, allow_nan=False))


def fit_head(features, labels, groups, rows):
    head = fit_svm((features[rows],), labels, groups[rows], rows)
    np.testing.assert_array_equal(head.fit_indices, rows)
    np.testing.assert_array_equal(head.support_indices, rows[head.estimator.support_])
    classes = np.unique(labels)
    masses = {}
    for label in classes:
        included = labels == label
        stems = groups[rows][included]
        weights = head.row_weights[included]
        unique = np.unique(stems)
        expected = len(rows) / (len(classes) * len(unique))
        for stem in unique:
            np.testing.assert_allclose(weights[stems == stem].sum(), expected, rtol=1e-10, atol=1e-10)
        masses[str(label)] = {"fields": int(included.sum()), "stems": len(unique),
                              "total_weight": float(weights.sum()), "weight_per_stem": expected}
    return head, {"fields": len(rows), "linked_stems": len(np.unique(groups[rows])), "classes": masses,
                  "supports": len(head.support_indices), "fit_indices_sha256": row_hash(rows),
                  "support_indices_sha256": row_hash(head.support_indices), "gamma": head.gamma, "C": head.estimator.C}


def replay_cli(args, folder, sample, rows, pm, ps):
    with TemporaryDirectory() as tmp:
        names = []
        for i, idx in enumerate(sample):
            row = rows.iloc[idx]
            path = Path(tmp) / f"field-{i:02d}.png"
            shutil.copyfile(args.raw_root / row.relative_path, path)
            checked(path, row.sha256)
            names.append(str(path))
        cmd = [sys.executable, str(Path(__file__).resolve()), "predict", "--checkpoint", str(folder / WEIGHTS_NAME),
               "--uni-weights", str(args.uni_weights), *names]
        output = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE).stdout
        records = [json.loads(line) for line in output.splitlines()]
        if [record["file"] for record in records] != names:
            raise ValueError("Raw serving did not preserve every query in order")
    raw_pm = np.asarray([r["malignancy_score"] for r in records])
    raw_ps = np.asarray([[r["conditional_subtype_scores"][s] for s in LABELS[1:]] for r in records])
    route, five = decisions(pm, ps)
    return {"source": "eight fitting fields, two smallest path hashes per magnification; singleton PNG inference",
            "fields": len(sample), "sample_indices_sha256": row_hash(sample),
            "gate_changes": sum(r["binary"] != ("malignant" if g else "benign") for r, g in zip(records, route)),
            "five_changes": sum(r["five_category"] != LABELS[y] for r, y in zip(records, five)),
            "conditional_changes": int(np.count_nonzero(raw_ps.argmax(1) != ps.argmax(1))),
            "max_gate_delta": float(np.max(np.abs(pm - raw_pm))), "max_subtype_delta": float(np.max(np.abs(ps - raw_ps)))}


def fit(args, folder):
    from scripts.replay_native_hybrid import CACHE_DIGESTS, source_data
    from scripts.run_breakhis_image_hybrid import LABELS as CODES, load_cache

    checked(args.decision, DECISION_SHA256)
    decision = json.loads(args.decision.read_text())
    if (decision["accepted"] is not True or decision["selected"] is not None or
            any(row["eligible"] for row in decision["candidates"].values())):
        raise ValueError("Expected the accepted no-qualifier rapid-study decision")
    base = Path(hybrid_svm.__file__).resolve().parents[1]
    sources = {"native_fields.py": checked(base / "magset/native_fields.py", READER_SHA256)}
    for name in ("hybrid_svm.py", "image_hybrid.py", "native_hybrid.py", "replay_native_hybrid.py",
                 "run_rapid_hybrid.py", "run_breakhis_image_hybrid.py"):
        subtree = "magset" if name in ("hybrid_svm.py", "image_hybrid.py", "native_hybrid.py") else "scripts"
        sources[name] = checked(base / subtree / name, decision["hashes"][name])
    rows, _, _, dev = source_data(args)
    paths = rows.relative_path.to_numpy(dtype=str)
    checked(args.uni_cache, CACHE_DIGESTS["uni"])
    features = load_cache(args.uni_cache, paths)
    checked(args.pixel_registry, CACHE_DIGESTS["conch"])
    with np.load(args.pixel_registry, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["paths"], paths)
        groups = linked_groups(rows.patient_group_conservative.to_numpy(), cache["pixels"])
    if features.shape != (len(rows), 1536) or len(dev) != 5111 or len(np.unique(groups[dev])) != 47:
        raise ValueError("Unexpected feature shape or development role")
    labels = rows.subtype_code.map(CODES).to_numpy(dtype=np.int64)
    mal = dev[labels[dev] > 0]
    gate, gate_receipt = fit_head(features, (labels[dev] > 0).astype(np.int64), groups, dev)
    subtype, subtype_receipt = fit_head(features, labels[mal], groups, mal)
    model = {"format": FORMAT, "role": ROLE, "gate": gate, "subtype": subtype}
    checkpoint = folder / WEIGHTS_NAME
    joblib.dump(model, checkpoint, compress=1)
    receipt = {"format": FORMAT, "role": ROLE, "decision_sha256": DECISION_SHA256,
               "fit_script_sha256": digest(Path(__file__)), "source_sha256": sources,
               "manifest_sha256": decision["manifest_sha256"], "roles_sha256": decision["gold_roles_sha256"],
               "uni_cache_sha256": CACHE_DIGESTS["uni"], "pixel_registry_sha256": CACHE_DIGESTS["conch"],
               "encoder_sha256": UNI_SHA256, "checkpoint_sha256": digest(checkpoint),
               "gate": gate_receipt, "subtype": subtype_receipt, "independent_evaluation": None,
               "packages": {p: version(p) for p in ("joblib", "numpy", "scikit-learn", "scipy", "timm", "torch", "torchvision")},
               "job": os.environ.get("SLURM_JOB_ID")}
    fit_path = folder / "fit.json"
    fit_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    development = rows.iloc[dev].copy()
    development["hash_order"] = [sha256(p.encode()).hexdigest() for p in development.relative_path]
    sample = development.sort_values("hash_order").groupby("magnification").head(2).index.to_numpy(dtype=np.int64)
    if len(sample) != 8 or not np.isin(sample, dev).all():
        raise ValueError("Unexpected engineering sample")
    pm, ps = score(model, features[sample])
    reloaded = load(checkpoint, fit_path)
    for before, after in zip((pm, ps), score(reloaded, features[sample])):
        np.testing.assert_array_equal(before, after)
    check = replay_cli(args, folder, sample, rows, pm, ps)
    check["checkpoint_reload_max_score_delta"] = 0.
    if any(check[key] for key in ("gate_changes", "conditional_changes", "five_changes")):
        raise ValueError(f"Development raw-versus-cache labels differ: {check}")
    (folder / "engineering-replay.json").write_text(json.dumps(check, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"checkpoint_sha256": receipt["checkpoint_sha256"], "replay": check}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    training = subs.add_parser("fit")
    for name in ("decision", "manifest", "gold", "uni-cache", "pixel-registry", "raw-root", "uni-weights", "output"):
        training.add_argument("--" + name, required=True, type=Path)
    inference = subs.add_parser("predict")
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--receipt", type=Path, help="Default is fit.json beside the checkpoint")
    inference.add_argument("--uni-weights", type=Path, required=True)
    inference.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    if args.action == "predict":
        predict(args)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            folder = Path(tmp) / "model"
            folder.mkdir()
            fit(args, folder)
            folder.rename(args.output)


if __name__ == "__main__":
    main()
