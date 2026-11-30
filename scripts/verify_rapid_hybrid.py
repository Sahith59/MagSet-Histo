#!/usr/bin/env python3
"""Recount the registered four-fold BreakHis development study without fitting models."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

if __package__:
    from . import verify_spatial_hybrid as spatial
else:
    import verify_spatial_hybrid as spatial

audit = spatial.audit
FAMILIES = ("center_svm", "retrieval", "texture_svm", "center_full")
READERS = ("joint", "uni", "conch")
METHODS = ("native_h1",) + tuple(f"{f}_{r}" for f in FAMILIES for r in READERS)
GOLD_PREDICTIONS = "974cbf353703ba635868674081b75ccbca0be3663aab86462f808cbfd1afe723"
GOLD_ROLES = "bbcd2e3b32006ce4d644e171700515f0fe236e0d0c9fa3901e94e04f642086a7"
NATIVE_HEADS = (
    "0fc78ad9c077d31175f4f58982d2b63a1b739ce7da0c2806519ac45f92fae813",
    "5339ecee5987ce539e2cdf8e6211370e418f619f6f5c45695cd0fc7a7238a245",
    "4d1d029736f3543474975c686b41356f321ed8e78d471525367748c3d348d51f",
    "874be1dfe12e6e7f8849cf226859a14b2f5b09ab434fe72a263255252686109b",
)
NATIVE_CACHE = "3dea6b8ee23dc5be72e52c276c77814d2a902cc0f51c2293ddae17e79dd53ace"


def streaming_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha_string(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def probabilities(z, name, n):
    pm, ps = z[name + "__pm"], z[name + "__ps"]
    audit.check(pm.shape == (n,) and ps.shape == (n, 4), f"{name} probability shape")
    for value in (pm, ps):
        audit.check(value.dtype.kind == "f" and np.isfinite(value).all() and
                    np.all((value >= 0) & (value <= 1)), f"{name} probability range")
    audit.check(np.allclose(ps.sum(axis=1), 1, rtol=0, atol=2e-6), f"{name} subtype sums")
    return pm, ps


def inspect_receipt(folder, receipt):
    hashes, artifacts = receipt["hashes"], receipt["artifacts"]
    audit.check(isinstance(hashes, dict) and hashes and all(sha_string(h) for h in hashes.values()),
                f"{folder.name} malformed source hashes")
    audit.check(isinstance(artifacts, dict) and artifacts, f"{folder.name} missing artifact hashes")
    required = {f"{f}_{r}.joblib" for f in FAMILIES[:3] for r in READERS}
    required |= {f"gate_{r}.joblib" for r in READERS}
    audit.check(required <= set(artifacts), f"{folder.name} missing trained artifacts {required - set(artifacts)}")
    for name, expected in artifacts.items():
        audit.check(Path(name).name == name and sha_string(expected), f"Invalid artifact record {name}")
        audit.check(streaming_digest(folder / name) == expected, f"{folder.name}/{name} hash mismatch")


def inspect_fitted_models(folder, receipt, inventory, groups, labels, conch, idx, archive):
    """Verify support roles and rederive sampled CONCH retrieval probabilities."""
    train = np.array(receipt["train_idx"], dtype=int)
    malignant = train[labels[train] > 0]
    zoom = np.array([int(row["magnification"]) for row in inventory])
    bank_rows = sorted(malignant, key=lambda i: (labels[i], groups[i], zoom[i], i))
    bank_rows = np.asarray(bank_rows, dtype="<i8")
    expected_digest = hashlib.sha256(bank_rows.tobytes()).hexdigest()
    bins, start = [], 0
    while start < len(bank_rows):
        i = bank_rows[start]
        key = (int(labels[i]), str(groups[i]), int(zoom[i]))
        end = start + 1
        while end < len(bank_rows):
            j = bank_rows[end]
            if (labels[j], groups[j], zoom[j]) != key:
                break
            end += 1
        bins.append({"label": key[0], "stem": key[1], "zoom": key[2], "start": start, "stop": end})
        start = end
    stem_sets = {label: {row["stem"] for row in bins if row["label"] == label} for label in range(1, 5)}
    bins_per_stem = {}
    for row in bins:
        key = (row["label"], row["stem"])
        bins_per_stem[key] = bins_per_stem.get(key, 0) + 1
    weights = np.empty(len(bank_rows))
    for row in bins:
        label, stem, a, b = (row[key] for key in ("label", "stem", "start", "stop"))
        weights[a:b] = 1.0 / (4 * len(stem_sets[label]) * bins_per_stem[label, stem] * (b-a))
    x = conch[bank_rows].astype(np.float64)
    mean = weights @ x
    centered = x - mean
    scale = np.maximum(np.sqrt(weights @ (centered * centered)), 1e-6)
    unit_bank = centered / scale
    unit_bank /= np.maximum(np.linalg.norm(unit_bank, axis=1, keepdims=True), 1e-12)
    for reader in READERS:
        name = "retrieval_" + reader
        model = joblib.load(folder / (name + ".joblib"))
        info = model["receipt"]
        readers = ["uni", "conch"] if reader == "joint" else [reader]
        audit.check(info == receipt["retrieval"][name] and info["row_index_space"] == "caller" and
                    info["readers"] == readers and info["bins"] == bins and
                    info["bank_indices_sha256"] == expected_digest and
                    np.array_equal(model["bank_row_indices"], bank_rows),
                    f"{folder.name} {name} bank identity or grouping mismatch")
        audit.check((info["field_top_fraction"], info["max_zoom_scores_per_stem"], info["softmax_temperature"])
                    == (0.25, 2, 0.1), f"{name} retrieval settings")
        width = sum(1536 if r == "uni" else 512 for r in readers)
        audit.check(model["bank"].shape == (len(bank_rows), width), f"{name} bank dimensions")
        if "conch" in readers:
            stats = model["normalizers"]["conch"]
            audit.check(np.allclose(stats["mean"], mean, atol=1e-9, rtol=1e-8) and
                        np.allclose(stats["scale"], scale, atol=1e-9, rtol=1e-8) and
                        np.allclose(model["bank"][:, -512:] * np.sqrt(len(readers)), unit_bank,
                                    atol=1e-8, rtol=1e-8), f"{name} CONCH fitting moments or bank mismatch")
        del model

    # Compute CONCH-only scores directly by descending sort, without the producer's partition routine.
    sample = np.unique([0, len(idx)//2, len(idx)-1])
    query = (conch[idx[sample]].astype(np.float64) - mean) / scale
    query /= np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-12)
    sims = query @ unit_bank.T
    class_columns = []
    for label in range(1, 5):
        stem_scores = []
        for stem in sorted(stem_sets[label]):
            views = []
            for row in bins:
                if (row["label"], row["stem"]) != (label, stem):
                    continue
                a, b = row["start"], row["stop"]
                ordered = np.sort(sims[:, a:b], axis=1)[:, ::-1]
                mass = (b-a) / 4
                n = int(mass)
                value = ordered[:, :n].sum(axis=1)
                if mass != n:
                    value += (mass-n) * ordered[:, n]
                views.append(value / mass)
            top = np.sort(np.column_stack(views), axis=1)[:, -2:]
            stem_scores.append(top.mean(axis=1))
        class_columns.append(np.column_stack(stem_scores).mean(axis=1))
    logits = np.column_stack(class_columns) / 0.1
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    ps = exp / exp.sum(axis=1, keepdims=True)
    error = float(np.max(np.abs(ps - archive["retrieval_conch__ps"][sample])))
    audit.check(error <= 2e-7, f"{folder.name} independent retrieval probability mismatch: {error}")

    svm_errors = {}
    for family in ("center_svm", "texture_svm", "gate"):
        wanted = train if family == "gate" else malignant
        for reader in READERS:
            name = f"{family}_{reader}"
            model = joblib.load(folder / (name + ".joblib"))
            fit = audit.integer_vector(np.asarray(model.fit_indices), "fit_indices")
            audit.check(set(fit.tolist()) == set(wanted.tolist()) and len(fit) == len(wanted),
                        f"{folder.name}/{name} SVM training roles")
            expected_support = fit[model.estimator.support_]
            audit.check(np.array_equal(model.support_indices, expected_support) and
                        len(model.support_features) == len(expected_support), f"{name} SVM supports")
            target = (labels[fit] > 0).astype(int) if family == "gate" else labels[fit]
            expected_weights = np.empty(len(fit), dtype=float)
            for label in np.unique(target):
                mask = target == label
                stem, inv, count = np.unique(groups[fit[mask]], return_inverse=True, return_counts=True)
                expected_weights[mask] = 1.0 / (len(stem) * count[inv])
            expected_weights *= len(fit) / expected_weights.sum()
            actual = np.asarray(model.row_weights, dtype=float)
            audit.check(actual.shape == expected_weights.shape and np.isfinite(actual).all() and
                        (actual > 0).all() and np.allclose(actual, expected_weights, rtol=1e-6, atol=1e-12),
                        f"{folder.name}/{name} class/stem weight mismatch")
            audit.check(np.isfinite(model.gamma) and model.gamma > 0 and model.estimator.C == 10.0,
                        f"{name} kernel settings")
            if reader == "conch" and family in ("center_svm", "gate"):
                # Rebuild this head's descriptor space and RBF margins directly on the CPU.
                training = conch[fit]
                mu, sd = training.mean(axis=0), np.maximum(training.std(axis=0), 1e-6)
                retained = model.normalizers[0]
                audit.check(np.allclose(retained.mean, mu, rtol=1e-6, atol=1e-6) and
                            np.allclose(retained.scale, sd, rtol=1e-6, atol=1e-6), f"{name} normalizer")

                def transform(a):
                    centered = (a - mu) / sd
                    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-9)

                normalized = transform(training)
                gamma = 1.0 / (normalized.shape[1] * normalized.var(dtype=np.float64))
                support = normalized[model.estimator.support_].astype(float)
                audit.check(np.allclose(support, model.support_features, atol=1e-6, rtol=1e-6) and
                            np.isclose(gamma, model.gamma, rtol=1e-6), f"{name} support or gamma")
                query = transform(conch[idx[sample]]).astype(float)
                squared = ((query[:, None, :] - support[None, :, :]) ** 2).sum(axis=2)
                gram = np.zeros((len(query), len(fit)))
                gram[:, model.estimator.support_] = np.exp(-gamma * squared)
                margins = model.estimator.decision_function(gram)
                if family == "gate":
                    scores = 1 / (1 + np.exp(-margins))
                    expected = archive["center_full_conch__pm"][sample]
                else:
                    exp = np.exp(margins - margins.max(axis=1, keepdims=True))
                    scores = exp / exp.sum(axis=1, keepdims=True)
                    expected = archive["center_svm_conch__ps"][sample]
                svm_errors[name] = float(np.max(np.abs(scores - expected)))
                audit.check(svm_errors[name] <= 2e-6, f"{folder.name}/{name} independent score mismatch")
            del model
    return {"independent_conch_kernel_max_score_errors": svm_errors, "retrieval_bank_rows": len(bank_rows), "retrieval_bank_indices_sha256": expected_digest,
            "subtype_stem_counts": {k: len(v) for k, v in stem_sets.items()},
            "independent_conch_retrieval_sample_rows": idx[sample].tolist(),
            "independent_conch_retrieval_max_probability_error": error}


def paired_interval(a, b, inverse, sizes, bootstrap):
    """Resample each stem as a unit, preserving all field and model pairings."""
    diff = a.astype(int) - b.astype(int)
    totals = np.bincount(inverse, weights=diff, minlength=len(sizes)).astype(np.int64)
    draws = 100 * (bootstrap @ totals) / (bootstrap @ sizes)
    audit.check(np.isfinite(draws).all(), "Nonfinite paired bootstrap replicate")
    lo, hi = np.quantile(draws, (0.025, 0.975))
    return {"gain": int((diff > 0).sum()), "loss": int((diff < 0).sum()),
            "net": int(diff.sum()), "delta_points": 100 * float(diff.mean()),
            "equal_stem_delta_points": 100 * float(np.mean(totals / sizes)),
            "lower_95": float(lo), "upper_95": float(hi)}


def verify(root, gold, manifest, conch_cache):
    audit.check(streaming_digest(gold / "predictions.npz") == GOLD_PREDICTIONS and
                streaming_digest(gold / "roles.json") == GOLD_ROLES, "Unrecognized earlier pilot")
    audit.check(streaming_digest(conch_cache) == NATIVE_CACHE, "Unrecognized native pixel/feature archive")
    inventory = audit.manifest_rows(manifest)
    labels = np.array([audit.FIVE[row["subtype_code"]] for row in inventory])
    groups = audit.components(inventory, conch_cache)
    with np.load(conch_cache, allow_pickle=False) as cache:
        conch = cache["feats"]
    audit.check(conch.shape == (len(labels), 512) and np.isfinite(conch).all(), "Bad native CONCH matrix")
    prior_roles = json.loads((gold / "roles.json").read_text())
    receipts, summaries, fold_scores = [], [], []
    by_method = {name: [] for name in METHODS}
    ordered_idx, ordered_fold = [], []
    source_hashes = None
    with np.load(gold / "predictions.npz", allow_pickle=False) as prior:
        position = {int(i): j for j, i in enumerate(prior["idx"])}
        for k in range(4):
            folder = root / f"fold-{k}"
            receipt = json.loads((folder / "fit.json").read_text())
            audit.check(receipt["fold"] == k and receipt["mode"] == "fold" and receipt["split"] == 0 and
                        receipt["selected"] is None and receipt["decision_sha256"] is None and
                        receipt["replay_max_abs_error"] == 0, f"Fold {k} mode or saved model replay")
            audit.check(receipt["native_checkpoint_sha256"] == NATIVE_HEADS[k] and
                        0 <= receipt["native_vs_gold_max_abs_error"] <= 1e-10, f"Fold {k} native reconstruction")
            inspect_receipt(folder, receipt)
            if source_hashes is None:
                source_hashes = receipt["hashes"]
            audit.check(receipt["hashes"] == source_hashes, f"Fold {k} uses different scientific sources")
            original = next(r for r in prior_roles if r["fold"] == k)
            for key in ("train_idx", "eval_idx"):
                actual = audit.role_indices(receipt[key], len(labels), key)
                audit.check(actual == set(original[key]), f"Fold {k} {key} differs from original")
            receipts.append({"fold": k, "split": 0, "train_idx": receipt["train_idx"],
                             "eval_idx": receipt["eval_idx"]})
            archive = folder / "predictions.npz"
            with np.load(archive, allow_pickle=False) as z:
                wanted = {"idx", "fold", "y5"} | {m + "__" + key for m in METHODS for key in ("pm", "ps")}
                audit.check(set(z.files) == wanted, f"Fold {k} method archive mismatch")
                idx, fold, y = (audit.integer_vector(z[key], key) for key in ("idx", "fold", "y5"))
                audit.check(idx.shape == y.shape == fold.shape and (fold == k).all() and
                            set(idx.tolist()) == set(original["eval_idx"]) and np.unique(idx).size == idx.size,
                            f"Fold {k} validation rows differ")
                audit.check(np.array_equal(y, labels[idx]), f"Fold {k} labels differ from inventory")
                old = [position[int(i)] for i in idx]
                audit.check(np.array_equal(prior["fold"][old], fold) and np.array_equal(prior["y5"][old], y),
                            f"Fold {k} labels differ from original archive")
                h1_pm, h1_ps = prior["native_h1__pm"][old], prior["native_h1__ps"][old]
                audit.check(np.array_equal(z["native_h1__pm"], h1_pm) and
                            np.array_equal(z["native_h1__ps"], h1_ps), f"Fold {k} H1 differs from frozen gold")
                for name in METHODS:
                    pm, ps = probabilities(z, name, len(idx))
                    if name.startswith("center_full_"):
                        suffix = name.removeprefix("center_full_")
                        audit.check(np.array_equal(ps, z[f"center_svm_{suffix}__ps"]),
                                    f"Fold {k} {name} changed its registered typer")
                    else:
                        audit.check(np.array_equal(pm, h1_pm), f"Fold {k} {name} changed the fixed router")
                    route, subtype = pm >= 0.5, ps.argmax(axis=1)
                    mets, _ = audit.recount(y, route, subtype)
                    fold_scores.append({"fold": k, "method": name, **mets})
                    by_method[name].append((route, subtype))
                fitted_checks = inspect_fitted_models(folder, receipt, inventory, groups, labels, conch, idx, z)
                ordered_idx.append(idx)
                ordered_fold.append(fold)
            summaries.append({"fold": k, "predictions_sha256": streaming_digest(archive),
                              "fit_sha256": streaming_digest(folder / "fit.json"),
                              "artifact_count": len(receipt["artifacts"]), **fitted_checks})
    idx, fold = np.concatenate(ordered_idx), np.concatenate(ordered_fold)
    audit.check(len(idx) == len(np.unique(idx)) == 5111, "Unexpected pooled field identities")
    roles, _ = spatial.verify_roles(receipts, inventory, groups, labels, idx, fold)
    y = labels[idx]
    stems, inverse, sizes = np.unique([inventory[i]["patient_group_conservative"] for i in idx],
                                      return_inverse=True, return_counts=True)
    audit.check(len(stems) == 47, "Unexpected stem support")
    rng = np.random.default_rng(20261130)
    bootstrap = rng.multinomial(len(stems), np.ones(len(stems)) / len(stems), size=5000)
    metrics, correct, binary, matrices = {}, {}, {}, {}
    for name in METHODS:
        route = np.concatenate([r for r, s in by_method[name]])
        subtype = np.concatenate([s for r, s in by_method[name]])
        metrics[name], matrices[name] = audit.recount(y, route, subtype)
        correct[name] = np.where(route, subtype + 1, 0) == y
        binary[name] = route == (y > 0)
    gates, comparisons = {}, []
    h1 = metrics["native_h1"]
    for candidate in FAMILIES:
        joint = candidate + "_joint"
        best = max((candidate + "_uni", candidate + "_conch"), key=lambda n: int(correct[n].sum()))
        m, ref = metrics[joint], metrics[best]
        diff = correct[joint].astype(int) - correct["native_h1"]
        fold_net = [int(diff[fold == k].sum()) for k in range(4)]
        for comp in ("native_h1", best):
            for metric, values in (("five", correct), ("binary", binary)):
                paired = paired_interval(values[joint], values[comp], inverse, sizes, bootstrap)
                comparisons.append({"candidate": joint, "reference": comp, "metric": metric, **paired})
                if comp == "native_h1" and metric == "five":
                    equal_stem = paired["equal_stem_delta_points"]
        checks = {
            "five_at_least_one_point_above_h1": 100 * int(diff.sum()) >= len(idx),
            "five_above_best_single": int(correct[joint].sum()) > int(correct[best].sum()),
            "macro_f1_at_least_best_single": m["macro_f1"] >= ref["macro_f1"],
            "macro_f1_at_least_h1": m["macro_f1"] >= h1["macro_f1"],
            "binary_at_least_h1": int(binary[joint].sum()) >= int(binary["native_h1"].sum()),
            "malignant_recall_at_least_h1": m["malignant_recall"] >= h1["malignant_recall"],
            "five_gain_in_two_or_more_folds": sum(n > 0 for n in fold_net) >= 2,
            "nonnegative_equal_stem_five_change": equal_stem >= 0,
        }
        gates[joint] = {"eligible": all(checks.values()), "best_single": best,
                        "checks": {c: bool(passed) for c, passed in checks.items()},
                        "five_net_correct_vs_h1": int(diff.sum()), "fold_net_correct_vs_h1": fold_net,
                        "equal_stem_five_delta_points_vs_h1": equal_stem}
    # Python max retains the first item for exact ties. FAMILIES is the preregistered tie order.
    eligible = [n for n in gates if gates[n]["eligible"]]
    selected = max(eligible, key=lambda n: (int(correct[n].sum()), metrics[n]["macro_f1"]), default=None)
    result = {
        "accepted": True, "selected": selected, "rows": len(idx), "candidates": gates,
        "roles": roles, "confusion_matrices": matrices, "fold_evidence": summaries,
        "hashes": source_hashes, "manifest_sha256": audit.MANIFEST_SHA256, "native_cache_sha256": NATIVE_CACHE,
        "gold_predictions_sha256": GOLD_PREDICTIONS, "gold_roles_sha256": GOLD_ROLES,
        "verifier_sha256": streaming_digest(Path(__file__)),
        "paired_interval": {"resamples": 5000, "seed": 20261130, "sampling_unit": "conservative stem",
                            "estimand": "conditional on saved predictions and development cohort"},
    }
    scores = [{"method": n, **metrics[n]} for n in METHODS]
    return result, scores, fold_scores, comparisons


def main():
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "gold", "manifest", "conch-cache", "output"):
        args.add_argument("--" + name, type=Path, required=True)
    opt = args.parse_args()
    result, scores, fold_scores, comparisons = verify(opt.root, opt.gold, opt.manifest, opt.conch_cache)
    opt.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("scores.csv", scores), ("by-fold.csv", fold_scores), ("paired.csv", comparisons)):
        with (opt.output / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    (opt.output / "decision.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"accepted": True, "selected": result["selected"], "rows": result["rows"]}))


if __name__ == "__main__":
    main()
