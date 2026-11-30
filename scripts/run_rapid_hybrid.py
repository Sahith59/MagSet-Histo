"""Produce one locked BreakHis development fold or the single verified retrospective follow-up."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from magset.hybrid_retrieval import fit_retrieval, predict_retrieval
from magset.image_hybrid import linked_groups
from magset.native_fields import digest
from magset.native_hybrid import NativeHybrid, decisions
from scripts.replay_native_hybrid import CACHE_DIGESTS, GOLD, source_data
from scripts.run_breakhis_image_hybrid import LABELS, MANIFEST_SHA256, load_cache


FAMILIES = ("center_svm", "retrieval", "texture_svm", "center_full")
READERS = ("joint", "uni", "conch")
RECOVERY_SHA = "d8f7680a7493163820c78f9d30e533341b02713fe17c3cb21a3347ee174a5eb8"
SPLIT_SHA = "29523ed3a7065466944d1e01bb0b658c310c86c1b3651a3f3bc771cd91d108de"
PLAN_SHA = "d825c8408ce43b558354cbfec4f8905d4beaa4323f4cdfad60837f9cf4c5b846"
VIEWS = (
    "1cc99fd7ea1b36a7c0b9ab43d1aa458992060425b58f96f02f9ad13fb5df2538",
    "0ed45d4270d829d299a861bb4f382978434aee9141500716531ef14b87e11140",
    "cb671e824f26361f4462d0e6ff2fd8acc565c7ea18e2271bfbbc515050502a53",
    "dfe46e95e3b38f6aaf4a7388feeea63c8d2c06085e0d5f4c24eaa0d47e2dca2a",
    "48ea6eb19fddad2be3473d7f278e948503413064dbb1a9c3c07ac67e158a3027",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_hash(path, expected):
    require(digest(path) == expected, f"Source digest differs for {path.name}")
    return expected


def initial_hashes(args):
    base = Path(__file__).resolve().parents[1]
    scientific = (Path(__file__), base / "magset/hybrid_svm.py", base / "magset/hybrid_retrieval.py",
                  base / "scripts/replay_native_hybrid.py", base / "magset/native_hybrid.py",
                  base / "magset/image_hybrid.py", base / "scripts/run_breakhis_image_hybrid.py")
    hashes = {p.name: digest(p) for p in scientific}
    hashes.update(manifest=MANIFEST_SHA256, gold_predictions=GOLD["predictions.npz"], gold_roles=GOLD["roles.json"],
                  plan=checked_hash(base / "docs/BREAKHIS_SUBTYPE_CHALLENGE_PLAN.md", PLAN_SHA),
                  recovery=checked_hash(args.native_models / "recovery.json", RECOVERY_SHA),
                  split0=checked_hash(args.previous / "outputs/results/split_0.npz", SPLIT_SHA))
    for i, expected in enumerate(VIEWS):
        hashes[f"view_{i}"] = checked_hash(args.cache / f"view-{i}.npz", expected)
    return hashes


def selected_followup(args, hashes):
    if args.mode == "fold":
        require(args.fold in range(4) and args.decision is None, "A fold run needs an index 0–3 only")
        return None
    require(args.fold is None and args.decision is not None, "A follow-up requires the verified decision only")
    decision = json.loads(args.decision.read_text())
    chosen = decision.get("selected")
    require(decision.get("accepted") is True and decision.get("rows") == 5111
            and chosen in {f"{f}_joint" for f in FAMILIES}, "No eligible, independently verified joint winner")
    candidate = decision["candidates"][chosen]
    require(candidate["eligible"] is True and candidate["checks"] and all(v is True for v in candidate["checks"].values()),
            "Selected candidate did not pass the fixed screens")
    require(decision["hashes"] == hashes and decision["gold_roles_sha256"] == GOLD["roles.json"]
            and decision["gold_predictions_sha256"] == GOLD["predictions.npz"], "Development scientific sources differ")
    require(digest(Path(__file__).with_name("verify_rapid_hybrid.py")) == decision["verifier_sha256"],
            "Unexpected decision verifier")
    return chosen


def feature_inputs(args):
    rows, roles, gold, eligible = source_data(args)
    y = rows.subtype_code.map(LABELS).to_numpy(dtype=np.int64)
    paths = rows.relative_path.to_numpy(dtype=str)
    caches = (args.previous / "outputs/cache/uni2.npz", args.cache / "conch_native.npz")
    for name, path in zip(("uni", "conch"), caches):
        checked_hash(path, CACHE_DIGESTS[name])
    center = tuple(load_cache(path, paths) for path in caches)
    require([a.shape for a in center] == [(7909, 1536), (7909, 512)], "Native feature dimensions")
    with np.load(caches[1], allow_pickle=False) as z:
        np.testing.assert_array_equal(z["paths"], paths)
        pixels = z["pixels"]
    with np.load(args.previous / "outputs/results/split_0.npz", allow_pickle=False) as z:
        outer = z["test_idx"]
    require(outer.dtype.kind in "iu" and outer.shape == (2116,) and len(np.unique(outer)) == len(outer)
            and outer.min() >= 0 and outer.max() < len(rows), "Historical split-0 indices changed")
    stems = rows.patient_group_conservative.to_numpy()
    groups = linked_groups(stems, pixels)
    np.testing.assert_array_equal(eligible, np.flatnonzero(~np.isin(groups, groups[outer])))
    require(len(np.unique(groups[eligible])) == 47 and len(np.unique(rows.case_id_raw.to_numpy()[outer])) == 23,
            "Unexpected eligible/test groups")
    fit, held = (eligible, outer) if args.mode == "followup" else (
        np.asarray(roles[args.fold]["train_idx"]), np.asarray(roles[args.fold]["eval_idx"]))
    for identifier in (groups, stems, pixels, rows.case_id_raw.to_numpy(), rows.sha256.to_numpy()):
        require(not np.intersect1d(identifier[fit], identifier[held]).size, "Fitting/evaluation identity overlap")
    return rows, gold, y, paths, groups, center, fit, held


def texture_features(cache, paths):
    blocks = []
    tiles = {reader: [] for reader in ("uni", "conch")}
    overview = {}
    for i in range(5):
        with np.load(cache / f"view-{i}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["paths"], paths)
            require(z["manifest_sha256"].item() == MANIFEST_SHA256 and int(z["view"]) == i, "View cache metadata")
            for name, width in (("uni", 1536), ("conch", 512)):
                feat = z[name]
                require(feat.shape == (len(paths), width) and feat.dtype == np.float32 and np.isfinite(feat).all(),
                        "View feature contents")
                if i == 0:
                    overview[name] = feat
                else:
                    tiles[name].append(feat)
    for name in ("uni", "conch"):
        stack = np.stack(tiles.pop(name), axis=1)
        blocks.extend((overview[name], stack.mean(axis=1, dtype=np.float32),
                       stack.std(axis=1, dtype=np.float32, ddof=0)))
    return tuple(blocks)


def reader_blocks(blocks, reader):
    mid = len(blocks) // 2
    return blocks if reader == "joint" else blocks[:mid] if reader == "uni" else blocks[mid:]


def slice_blocks(blocks, rows):
    return tuple(block[rows] for block in blocks)


def native_baseline(args, center, fit, held, groups, gold):
    role = "development-refit" if args.mode == "followup" else f"fold-{args.fold}"
    record = json.loads((args.native_models / "recovery.json").read_text())["models"][role]
    path = args.native_models / f"{role}.joblib"
    checked_hash(path, record["sha256"])
    model = NativeHybrid.load(path)
    require(model.training["role"] == role and model.training["roles_sha256"] == GOLD["roles.json"]
            and model.training["train_fields"] == len(fit) and model.training["train_groups"] == len(set(groups[fit])),
            "Native H1 trained role mismatch")
    pm, ps = model.predict(*slice_blocks(center, held))
    error = 0.
    if args.mode == "fold":
        mask = gold["fold"] == args.fold
        np.testing.assert_array_equal(held, gold["idx"][mask])
        old_pm, old_ps = gold["native_h1__pm"][mask], gold["native_h1__ps"][mask]
        for score, frozen in ((pm, old_pm), (ps, old_ps)):
            np.testing.assert_allclose(score, frozen, rtol=0, atol=1e-10)
            error = max(error, float(np.max(np.abs(score - frozen))))
        for score, frozen in zip(decisions(pm, ps), decisions(old_pm, old_ps)):
            np.testing.assert_array_equal(score, frozen)
        np.testing.assert_array_equal(ps.argmax(1), old_ps.argmax(1))
        pm, ps = old_pm, old_ps
    return (pm, ps), record["sha256"], error


def save_replay(out, name, model, predict):
    path = out / (name + ".joblib")
    first = predict(model)
    joblib.dump(model, path, compress=1)
    replay = predict(joblib.load(path))
    np.testing.assert_array_equal(first, replay)
    require(np.all(np.isfinite(replay)) and np.all((replay >= 0) & (replay <= 1)), f"{name}: invalid scores")
    if replay.ndim == 2:
        require(replay.shape[1] == 4 and np.allclose(replay.sum(axis=1), 1, rtol=0, atol=1e-9),
                f"{name}: invalid subtype scores")
    return replay


def svm_scores(out, name, blocks, fit, held, y, groups, audit):
    from magset.hybrid_svm import fit_svm

    gate = name.startswith("gate_")
    labels = (y[fit] > 0).astype(np.int64) if gate else y[fit]
    head = fit_svm(slice_blocks(blocks, fit), labels, groups[fit], fit)
    np.testing.assert_array_equal(head.fit_indices, fit)
    np.testing.assert_array_equal(head.support_indices, fit[head.estimator.support_])
    classes = np.unique(labels)
    masses = {}
    for cls in classes:
        subset = labels == cls
        ids = groups[fit][subset]
        mass = head.row_weights[subset]
        n_groups = len(np.unique(ids))
        for stem in np.unique(ids):
            np.testing.assert_allclose(mass[ids == stem].sum(), len(fit) / (len(classes) * n_groups),
                                       rtol=1e-10, atol=1e-10)
        masses[str(int(cls))] = {"fields": int(subset.sum()), "groups": n_groups, "total_weight": float(mass.sum())}
    audit[name] = {"gamma": float(head.gamma), "fit_count": len(fit), "support_count": len(head.support_indices),
                   "support_indices_sha256": hashlib.sha256(np.asarray(head.support_indices, dtype="<i8").tobytes()).hexdigest(),
                   "fit_indices_sha256": hashlib.sha256(np.asarray(fit, dtype="<i8").tobytes()).hexdigest(),
                   "class_mass": masses}
    fields = slice_blocks(blocks, held)
    scores = save_replay(out, name, head, lambda m: m.predict_scores(fields))
    require(scores.shape == ((len(held),) if gate else (len(held), 4)), f"{name} produced wrong shape")
    return scores


def retrieval_scores(out, reader, center, fit, held, y, groups, zoom):
    def inputs(indices):
        return (None if reader == "conch" else center[0][indices],
                None if reader == "uni" else center[1][indices])
    model = fit_retrieval(*inputs(fit), y[fit], groups[fit], zoom[fit], row_indices=fit)
    np.testing.assert_array_equal(np.sort(model["bank_row_indices"]), np.sort(fit[y[fit] > 0]))
    fields = inputs(held)
    scores = save_replay(out, "retrieval_" + reader, model, lambda m: predict_retrieval(m, *fields))
    require(scores.shape == (len(held), 4), "Retrieval produced wrong shape")
    return scores, model["receipt"]


def produce(args, out):
    hashes = initial_hashes(args)
    hashes.update(CACHE_DIGESTS)
    chosen = selected_followup(args, hashes)
    rows, gold, y, paths, groups, center, fit, held = feature_inputs(args)
    baseline, native_hash, error = native_baseline(args, center, fit, held, groups, gold)
    methods = {chosen} if chosen else {f"{family}_{reader}" for family in FAMILIES for reader in READERS}
    texture = texture_features(args.cache, paths) if any(n.startswith("texture_svm_") for n in methods) else None
    zoom = rows.magnification.to_numpy()
    mal = fit[y[fit] > 0]
    predictions = {"native_h1": baseline}
    banks = {}
    svm_audit = {}
    for reader in READERS:
        center_name = "center_svm_" + reader
        full_name = "center_full_" + reader
        if center_name in methods or full_name in methods:
            blocks = reader_blocks(center, reader)
            ps = svm_scores(out, center_name, blocks, mal, held, y, groups, svm_audit)
            if center_name in methods:
                predictions[center_name] = (baseline[0], ps)
            if full_name in methods:
                pm = svm_scores(out, "gate_" + reader, blocks, fit, held, y, groups, svm_audit)
                predictions[full_name] = (pm, ps)
        name = "texture_svm_" + reader
        if name in methods:
            ps = svm_scores(out, name, reader_blocks(texture, reader), mal, held, y, groups, svm_audit)
            predictions[name] = (baseline[0], ps)
        name = "retrieval_" + reader
        if name in methods:
            ps, banks[name] = retrieval_scores(out, reader, center, fit, held, y, groups, zoom)
            predictions[name] = (baseline[0], ps)
    require(set(predictions) == methods | {"native_h1"}, "Missing predictions")
    fold = int(args.fold) if args.mode == "fold" else 0
    arrays = {"idx": held, "fold": np.full(len(held), fold, dtype=np.int64), "y5": y[held]}
    for name, (pm, ps) in predictions.items():
        arrays[name + "__pm"] = pm
        arrays[name + "__ps"] = ps
    np.savez_compressed(out / "predictions.npz", **arrays)
    artifacts = {p.name: digest(p) for p in sorted(out.iterdir())}
    receipt = {"mode": args.mode, "fold": fold, "split": 0, "selected": chosen, "hashes": hashes,
               "train_idx": fit.tolist(), "eval_idx": held.tolist(), "artifacts": artifacts,
               "native_checkpoint_sha256": native_hash, "native_vs_gold_max_abs_error": error if not chosen else None,
               "replay_max_abs_error": 0.0, "retrieval": banks, "svm": svm_audit, "job": os.environ.get("SLURM_JOB_ID"),
               "decision_sha256": digest(args.decision) if chosen else None}
    (out / "fit.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fold", "followup"], required=True)
    parser.add_argument("--fold", choices=range(4), type=int)
    parser.add_argument("--decision", type=Path)
    for name in ("manifest", "gold", "previous", "cache", "native-models", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=args.output.name + ".tmp-") as tmp:
        work = Path(tmp) / "run"
        work.mkdir()
        produce(args, work)
        work.rename(args.output)
    print(f"Completed {args.mode}: {args.output}", flush=True)


if __name__ == "__main__":
    main()
