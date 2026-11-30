#!/usr/bin/env python3
"""Audit only the prospectively selected method on the reused split-zero test fields."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit, softmax

if __package__:
    from . import verify_rapid_hybrid as dev
else:
    import verify_rapid_hybrid as dev

audit = dev.audit
SPLIT_SHA = "29523ed3a7065466944d1e01bb0b658c310c86c1b3651a3f3bc771cd91d108de"
HEAD_SHA = "bb407cdff6c553230496a42e3bc39609d55e9ab7b7855519130778d47e092ad7"


def winner(decision_file):
    d = json.loads(decision_file.read_text())
    method = d.get("selected")
    audit.check(d.get("accepted") is True and d.get("rows") == 5111 and
                method in {f + "_joint" for f in dev.FAMILIES}, "No eligible sealed development choice")
    audit.check(d["verifier_sha256"] == dev.streaming_digest(Path(dev.__file__)) and
                d["gold_predictions_sha256"] == dev.GOLD_PREDICTIONS and d["gold_roles_sha256"] == dev.GOLD_ROLES,
                "Unexpected development verifier or source")
    checked = d["candidates"]
    audit.check(set(checked) == {f + "_joint" for f in dev.FAMILIES}, "Incomplete development comparison")
    ranked = audit.read_scores(decision_file.parent / "scores.csv")
    admitted = []
    for family in dev.FAMILIES:
        name = family + "_joint"
        record = checked[name]
        audit.check(len(record["checks"]) == 8 and
                    record["eligible"] == all(v is True for v in record["checks"].values()),
                    f"Development gate summary differs for {name}")
        if record["eligible"]:
            # Use exact net counts, then fixed-label macro F1, then original family order.
            admitted.append(name)
    audit.check(admitted and method == max(admitted, key=lambda m:
                (checked[m]["five_net_correct_vs_h1"], float(ranked[m]["macro_f1"]))),
                "Follow-up winner differs from eligible development ranking")
    return d, method


def verify_timing(history, checker_job, followup_job):
    if history is None and checker_job is None:
        return {"scheduler_order_checked": False, "decision_bound_by_hash": True}
    audit.check(history and checker_job, "Specify both the Slurm ledger and the decision-check job ID")
    with history.open() as f:
        jobs = {r["JobID"]: r for r in csv.DictReader(f, delimiter="|")}
    validation, later = jobs[str(checker_job)], jobs[str(followup_job)]
    audit.check(all(r["State"] == "COMPLETED" and r["ExitCode"] == "0:0" for r in (validation, later)),
                "Scheduler history has an incomplete job")
    finish, start = validation["End"], later["Start"]
    audit.check(datetime.fromisoformat(finish) <= datetime.fromisoformat(start),
                "Follow-up started before the development verifier finished")
    return {"scheduler_order_checked": True, "verifier_job": checker_job, "verifier_end": finish,
            "followup_job": followup_job, "followup_start": start, "decision_bound_by_hash": True}


def read_centers(path, native_path, paths, hashes):
    out = []
    for key, source, width in (("uni", path, 1536), ("conch", native_path, 512)):
        audit.check(dev.streaming_digest(source) == hashes[key], f"{key} cache digest")
        with np.load(source, allow_pickle=(key == "uni")) as z:
            rows = z["paths"].astype(str)
            audit.check(len(rows) == len(paths) and all(a == b or a.endswith("/" + b)
                        for a, b in zip(rows, paths)), f"{key} cache order")
            x = z["feats"]
            audit.check(x.shape == (len(paths), width) and x.dtype == np.float32 and np.isfinite(x).all(),
                        f"{key} feature shape or dtype")
            out.append(x)
    return out


def texture_query(directory, hashes, rows, paths):
    data = {"uni": [], "conch": []}
    for i in range(5):
        source = directory / f"view-{i}.npz"
        audit.check(dev.streaming_digest(source) == hashes[f"view_{i}"], f"Spatial cache {i} digest")
        with np.load(source, allow_pickle=False) as z:
            audit.check(np.array_equal(z["paths"], paths) and int(z["view"]) == i, "Spatial view order")
            for name in data:
                data[name].append(z[name][rows])
    result = []
    for name in ("uni", "conch"):
        detail = np.stack(data[name][1:], axis=1)
        result.extend((data[name][0], detail.mean(axis=1), detail.std(axis=1)))
    return result


def score_kernel(model, query, expected_fit, labels, groups, binary):
    fit = audit.integer_vector(np.asarray(model.fit_indices), "fit_indices")
    audit.check(set(fit.tolist()) == expected_fit and len(fit) == len(expected_fit),
                "Kernel fitting rows differ from purged role")
    audit.check(np.array_equal(model.support_indices, fit[model.estimator.support_]) and
                len(model.support_features) == len(model.support_indices), "Invalid kernel support identities")
    y = (labels[fit] > 0).astype(int) if binary else labels[fit]
    expected_weights = np.empty(len(fit))
    for c in np.unique(y):
        selected = y == c
        g, inv, n = np.unique(groups[fit][selected], return_inverse=True, return_counts=True)
        expected_weights[selected] = len(fit) / (len(np.unique(y)) * len(g) * n[inv])
    audit.check(np.allclose(expected_weights, model.row_weights, rtol=1e-7, atol=1e-12) and
                np.array_equal(model.estimator.classes_, np.unique(y)) and model.estimator.C == 10,
                "Kernel outcome order, weights or regularizer changed")
    features = []
    audit.check(len(query) == len(model.normalizers), "Wrong kernel input blocks")
    for x, norm in zip(query, model.normalizers):
        v = (x - norm.mean) / norm.scale
        features.append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))
    joined = (np.concatenate(features, axis=1) / np.float32(np.sqrt(len(features)))).astype(float)
    support = np.asarray(model.support_features, dtype=np.float64)
    dist = np.maximum(0, (joined**2).sum(axis=1)[:, None] + (support**2).sum(axis=1)[None, :] - 2 * (joined @ support.T))
    gram = np.zeros((len(joined), len(fit)))
    gram[:, model.estimator.support_] = np.exp(-model.gamma * dist)
    margin = model.estimator.decision_function(gram)
    return expit(margin) if binary else softmax(margin, axis=1)


def score_retrieval(model, query, expected_fit, labels, groups, zoom):
    bank = audit.integer_vector(np.asarray(model["bank_row_indices"]), "retrieval bank indices")
    ordered = sorted(expected_fit, key=lambda i: (labels[i], groups[i], zoom[i], i))
    audit.check(np.array_equal(bank, ordered) and model["receipt"]["readers"] == ["uni", "conch"] and
                (model["receipt"]["field_top_fraction"], model["receipt"]["max_zoom_scores_per_stem"],
                 model["receipt"]["softmax_temperature"]) == (.25, 2, .1), "Retrieval bank or settings changed")
    directions = []
    for x, reader in zip(query, ("uni", "conch")):
        norm = model["normalizers"][reader]
        v = (x - norm["mean"]) / norm["scale"]
        directions.append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))
    sims = (np.column_stack(directions) / np.sqrt(2)) @ model["bank"].T
    classes = []
    for label in range(1, 5):
        stems = []
        class_mask = labels[bank] == label
        for stem in np.unique(groups[bank][class_mask]):
            stem_mask = class_mask & (groups[bank] == stem)
            pooled = []
            for mag in np.unique(zoom[bank][stem_mask]):
                values = np.sort(sims[:, stem_mask & (zoom[bank] == mag)], axis=1)[:, ::-1]
                mass = values.shape[1] / 4
                whole = int(mass)
                scores = values[:, :whole].sum(axis=1)
                if mass > whole:
                    scores += (mass - whole) * values[:, whole]
                pooled.append(scores / mass)
            stems.append(np.sort(np.column_stack(pooled), axis=1)[:, -2:].mean(axis=1))
        classes.append(np.column_stack(stems).mean(axis=1))
    return softmax(np.column_stack(classes) / .1, axis=1)


def verify(args):
    decision, name = winner(args.decision)  # No follow-up evidence is read before eligibility.
    root = args.root
    receipt = json.loads((root / "fit.json").read_text())
    audit.check(receipt["mode"] == "followup" and receipt["selected"] == name and
                receipt["split"] == 0 and receipt["fold"] == 0 and receipt["replay_max_abs_error"] == 0 and
                receipt["decision_sha256"] == dev.streaming_digest(args.decision) and
                receipt["hashes"] == decision["hashes"], "Follow-up was not bound to this decision and recipe")
    timing = verify_timing(args.slurm_history, args.verifier_job, receipt.get("job"))
    hashes = decision["hashes"]
    audit.check(hashes["manifest"] == audit.MANIFEST_SHA256 and hashes["conch"] == dev.NATIVE_CACHE and
                hashes["split0"] == dev.streaming_digest(args.split_file) == SPLIT_SHA and
                receipt["native_checkpoint_sha256"] == dev.streaming_digest(args.native_model) == HEAD_SHA,
                "Unexpected dataset, split or native H1 source")
    with np.load(args.split_file, allow_pickle=False) as archive:
        published_idx = audit.integer_vector(archive["test_idx"], "original test indices")
    inventory = audit.manifest_rows(args.manifest)
    paths = [r["relative_path"] for r in inventory]
    labels = np.array([audit.FIVE[r["subtype_code"]] for r in inventory])
    groups = audit.components(inventory, args.conch_cache)
    stems = np.array([r["patient_group_conservative"] for r in inventory])
    ids = np.array([r["case_id_raw"] for r in inventory])
    zoom = np.array([int(r["magnification"]) for r in inventory])
    held = audit.role_indices(receipt["eval_idx"], len(labels), "eval_idx")
    train = audit.role_indices(receipt["train_idx"], len(labels), "train_idx")
    audit.check(len(held) == len(published_idx) == 2116 and len(train) == 5111 and
                held == set(published_idx.tolist()) == audit.outer_test_rows(inventory, 0) and
                train == set(np.flatnonzero(~np.isin(groups, groups[list(held)]))) and
                len(set(ids[list(held)])) == 23, "Unexpected held-out or component-purged training roles")
    for key in ("case_id_raw", "sha256", "relative_path", "patient_group_conservative"):
        audit.check({inventory[i][key] for i in held}.isdisjoint(inventory[i][key] for i in train),
                    f"Train/test overlap by {key}")
    family = name.removesuffix("_joint")
    subtype_file = ("center_svm_joint" if family == "center_full" else name) + ".joblib"
    artifacts = {"predictions.npz", subtype_file}
    if family == "center_full":
        artifacts.add("gate_joint.joblib")
    audit.check(set(receipt["artifacts"]) == artifacts and {p.name for p in root.glob("*.joblib")}
                == artifacts - {"predictions.npz"}, "Unexpected fitted models in this follow-up")
    for filename in artifacts:
        audit.check(dev.streaming_digest(root / filename) == receipt["artifacts"][filename],
                    f"Changed follow-up artifact {filename}")

    with np.load(root / "predictions.npz", allow_pickle=False) as z:
        expected = {"idx", "fold", "y5"} | {m+"__"+s for m in (name, "native_h1") for s in ("pm", "ps")}
        audit.check(set(z.files) == expected, "Unselected or missing model output in follow-up")
        idx, fold, truth = (audit.integer_vector(z[k], k) for k in ("idx", "fold", "y5"))
        audit.check(np.array_equal(np.sort(idx), np.sort(published_idx)) and
                    np.array_equal(fold, np.zeros(len(idx), dtype=int)) and np.array_equal(truth, labels[idx]),
                    "Saved test predictions differ from original field IDs, fold or labels")
        pm, ps = dev.probabilities(z, name, len(idx))
        old_pm, old_ps = dev.probabilities(z, "native_h1", len(idx))
    center = read_centers(args.uni_cache, args.conch_cache, paths, hashes)
    model = joblib.load(args.native_model)["model"]
    audit.check(model.training["role"] == "development-refit" and model.training["train_fields"] == len(train) and
                model.training["roles_sha256"] == dev.GOLD_ROLES, "Unexpected native control fit")
    base_pm, base_ps = model.predict(*(x[idx] for x in center))
    audit.check(np.allclose(base_pm, old_pm, atol=1e-10, rtol=0) and
                np.allclose(base_ps, old_ps, atol=1e-10, rtol=0), "Native control replay failed")
    sample = np.unique([0, len(idx)//2, len(idx)-1])
    query = [x[idx[sample]] for x in center]
    train_mal = {i for i in train if labels[i] > 0}
    subtype_head = joblib.load(root / subtype_file)
    if family == "retrieval":
        scores = score_retrieval(subtype_head, query, train_mal, labels, groups, zoom)
    else:
        features = texture_query(args.conch_cache.parent, hashes, idx[sample], paths) if family == "texture_svm" else query
        scores = score_kernel(subtype_head, features, train_mal, labels, groups, False)
    perror = float(np.max(np.abs(scores - ps[sample])))
    audit.check(perror <= 2e-6, "Independent selected subtype score replay failed")
    if family == "center_full":
        gate_scores = score_kernel(joblib.load(root / "gate_joint.joblib"), query, train, labels, groups, True)
        audit.check(np.allclose(gate_scores, pm[sample], rtol=0, atol=2e-6), "Independent gate replay failed")
    else:
        audit.check(np.array_equal(pm, old_pm), "Selected fixed router differs from H1")
    methods, paired, correct = {}, {}, {}
    for m, p, conditional in ((name, pm, ps), ("native_h1", old_pm, old_ps)):
        route, subtype = p >= 0.5, conditional.argmax(axis=1)
        results, matrix = audit.recount(truth, route, subtype)
        methods[m] = {"metrics": results, "confusion": matrix}
        correct[m] = {"five": np.where(route, subtype+1, 0) == truth, "binary": route == (truth > 0)}
    keys, inverse, sizes = np.unique(stems[idx], return_inverse=True, return_counts=True)
    bootstrap = np.random.default_rng(20261130).multinomial(len(keys), np.full(len(keys), 1/len(keys)), size=5000)
    for metric in ("five", "binary"):
        paired[metric] = dev.paired_interval(correct[name][metric], correct["native_h1"][metric],
                                              inverse, sizes, bootstrap)
    return {"accepted": True, "protocol": "single previously seen split-0 retrospective follow-up",
            "selected": name, "rows": len(idx), "train_rows": len(train), "test_filename_ids": len(set(ids[idx])),
            "test_stems": len(keys), "test_components": len(set(groups[idx])), "train_stems": len(set(stems[list(train)])),
            "class_support": np.bincount(truth, minlength=5).tolist(), "methods": methods, "paired": paired,
            "bootstrap": {"resamples": 5000, "unit": "conservative stem", "seed": 20261130},
            "sample_rows_replayed": idx[sample].tolist(), "subtype_max_sample_score_error": perror,
            "temporal_evidence": timing, "decision_sha256": receipt["decision_sha256"],
            "source_hashes": hashes, "fit_receipt_sha256": dev.streaming_digest(root / "fit.json"),
            "predictions_sha256": receipt["artifacts"]["predictions.npz"], "verifier_sha256": dev.streaming_digest(Path(__file__))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "decision", "split-file", "manifest", "conch-cache", "uni-cache", "native-model", "output"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--slurm-history", type=Path, help="Optional pipe-delimited sacct history with verifier and follow-up jobs")
    p.add_argument("--verifier-job", help="ID of the development archive verification job in that history")
    args = p.parse_args()
    result = verify(args)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "followup-review.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"accepted": True, "selected": result["selected"], "rows": result["rows"]}))
