#!/usr/bin/env python3
"""Recount the final breast-reader pilot and compare it with the locked spatial archive."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import verify_spatial_hybrid as spatial
else:
    import verify_spatial_hybrid as spatial


audit = spatial.audit
METHODS = {"breast_joint", "breast_uni", "breast_only"}
SPATIAL_PREDICTIONS = "974cbf353703ba635868674081b75ccbca0be3663aab86462f808cbfd1afe723"


def verify(run, manifest, previous, pixels=None):
    historical_path = previous / "predictions.npz"
    audit.check(audit.digest(historical_path) == SPATIAL_PREDICTIONS,
                "Expected the original verified four-fold spatial prediction archive")
    historical = spatial.verify(previous, manifest, pixels=pixels)
    inventory = audit.manifest_rows(manifest)
    labels = np.array([audit.FIVE[row["subtype_code"]] for row in inventory])
    groups = audit.components(inventory, pixels)
    rolefile = run / "roles.json"
    records = json.loads(rolefile.read_text())
    audit.check(isinstance(records, list) and len(records) == 4, "Expected four pilot folds")
    scorefile, foldfile = run / "scores.csv", run / "by-fold.csv"
    scores = audit.read_scores(scorefile)
    fold_scores = spatial.stored_fold_scores(foldfile)
    audit.check(set(scores) == METHODS, "Incorrect breast-reader pilot methods")
    audit.check(set(fold_scores) == {(k, method) for k in range(4) for method in METHODS},
                "Incorrect breast-reader by-fold methods")
    archive = run / "predictions.npz"
    correct, methods = {}, {}
    with np.load(archive, allow_pickle=False) as saved:
        expected = {"idx", "fold", "y5"} | {f"{m}__{s}" for m in METHODS for s in ("pm", "ps", "theta")}
        audit.check(set(saved.files) == expected, "Unexpected prediction keys")
        idx, fold, truth = (audit.integer_vector(saved[key], key) for key in ("idx", "fold", "y5"))
        audit.check(idx.shape == fold.shape == truth.shape == (5111,) and
                    idx.min() >= 0 and idx.max() < len(labels), "Invalid pilot row inventory")
        audit.check(np.unique(idx).size == len(idx) and np.array_equal(labels[idx], truth),
                    "Duplicate rows or manifest labels differ")
        roles, _ = spatial.verify_roles(records, inventory, groups, labels, idx, fold)
        for method in sorted(METHODS):
            route, subtype = audit.parse_probabilities(saved, method, len(idx))
            audit.check(np.all(saved[method + "__theta"] == 0.5), f"Fixed gate differs for {method}")
            correct[method] = truth == np.where(route, subtype + 1, 0)
            metrics, matrix = audit.recount(truth, route, subtype)
            spatial.check_scores(metrics, scores[method], method)
            by_fold = {}
            for k in range(4):
                select = fold == k
                local, local_matrix = audit.recount(truth[select], route[select], subtype[select])
                spatial.check_scores(local, fold_scores[k, method], f"fold {k}, {method}")
                by_fold[k] = {"metrics": local, "confusion": local_matrix}
            methods[method] = {"metrics": metrics, "confusion": matrix, "by_fold": by_fold}

    with np.load(historical_path, allow_pickle=False) as old:
        sorted_old = np.argsort(old["idx"])
        sorted_new = np.argsort(idx)
        for field, array in (("idx", idx), ("fold", fold), ("y5", truth)):
            audit.check(np.array_equal(old[field][sorted_old], array[sorted_new]),
                        f"Prior and current archives differ on {field}")
        prior_correct = {}
        for method in sorted(historical["methods"]):
            route, subtype = audit.parse_probabilities(old, method, len(idx))
            prior_correct[method] = (old["y5"] == np.where(route, subtype + 1, 0))[sorted_old]

    joint = methods["breast_joint"]["metrics"]
    single = max(("breast_uni", "breast_only"), key=lambda name: int(correct[name].sum()))
    reference = methods[single]["metrics"]
    uni = methods["breast_uni"]["metrics"]
    delta = correct["breast_joint"].astype(int) - correct[single]
    fold_delta = [100 * float(delta[fold == k].mean()) for k in range(4)]
    stems, inverse = np.unique([inventory[i]["patient_group_conservative"] for i in idx], return_inverse=True)
    stem_delta = np.bincount(inverse, weights=delta) / np.bincount(inverse)
    old_deltas = {}
    for method, old_exact in prior_correct.items():
        matched = correct["breast_joint"][sorted_new].astype(int) - old_exact
        prior_metrics = historical["methods"][method]["metrics"]
        old_deltas[method] = {
            "net_correct": int(matched.sum()), "gained_fields": int((matched > 0).sum()),
            "lost_fields": int((matched < 0).sum()), "five_delta_points": 100 * float(matched.mean()),
            "binary_delta_points": joint["binary"] - prior_metrics["binary"],
            "macro_f1_delta": joint["macro_f1"] - prior_metrics["macro_f1"],
        }
    best_prior = max(prior_correct, key=lambda name: int(prior_correct[name].sum()))
    checks = {
        "five_gain_at_least_one_point": 100 * int(delta.sum()) >= len(idx),
        "macro_at_least_best_single": joint["macro_f1"] >= reference["macro_f1"],
        "binary_at_least_best_single": joint["binary"] >= reference["binary"],
        "binary_within_one_point_of_breast_uni": joint["binary"] >= uni["binary"] - 1,
        "malignant_recall_within_two_points_of_breast_uni":
            joint["malignant_recall"] >= uni["malignant_recall"] - 2,
        "five_gain_in_at_least_two_folds": sum(x > 0 for x in fold_delta) >= 2,
        "equal_stem_five_at_least_best_single": stem_delta.mean() >= 0,
        "five_over_all_seven_previous_methods": all(d["net_correct"] > 0 for d in old_deltas.values()),
    }
    gate = {
        "eligible": all(checks.values()), "reference": single, "previous_best_five": best_prior,
        "checks": {key: bool(value) for key, value in checks.items()},
        "five_delta_points": 100 * float(delta.mean()), "five_net_correct": int(delta.sum()),
        "macro_f1_delta": joint["macro_f1"] - reference["macro_f1"],
        "binary_delta_points": joint["binary"] - reference["binary"],
        "binary_delta_vs_breast_uni_points": joint["binary"] - uni["binary"],
        "malignant_recall_delta_vs_breast_uni_points": joint["malignant_recall"] - uni["malignant_recall"],
        "fold_five_deltas_points": fold_delta, "equal_stem_five_delta_points": 100 * float(stem_delta.mean()),
        "stem_five_deltas_points": dict(zip(stems.tolist(), (100 * stem_delta).tolist())),
        "paired_against_previous": old_deltas,
    }
    return {
        "accepted": True, "rows": len(idx), "roles": roles, "gate": gate, "methods": methods,
        "decoded_pixels_checked": pixels is not None, "pixels_sha256": historical["pixels_sha256"],
        "manifest_sha256": audit.MANIFEST_SHA256, "predictions_sha256": audit.digest(archive),
        "previous_predictions_sha256": SPATIAL_PREDICTIONS, "roles_sha256": audit.digest(rolefile),
        "scores_sha256": audit.digest(scorefile), "fold_scores_sha256": audit.digest(foldfile),
        "verifier_sha256": audit.digest(Path(__file__)), "spatial_verifier_sha256": audit.digest(Path(spatial.__file__)),
        "recount_source_sha256": audit.digest(Path(audit.__file__)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--spatial", type=Path, required=True, help="Original pooled four-fold spatial run")
    parser.add_argument("--pixels", type=Path, help="Decoded RGB identities in canonical manifest order")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(verify(args.run, args.manifest, args.spatial, args.pixels), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")
