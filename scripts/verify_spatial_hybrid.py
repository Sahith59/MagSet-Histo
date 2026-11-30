#!/usr/bin/env python3
"""Independently verify the BreakHis spatial pilot or one matched outer split."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import verify_breakhis_hybrid as audit
else:
    import verify_breakhis_hybrid as audit


PILOT_METHODS = {
    "spatial_joint", "spatial_uni", "spatial_conch", "center_joint",
    "context_joint", "native_h1", "native_uni",
}
OUTER_CONTROLS = {"refit_sslvl", "refit_uni2_linear"}


def four_folds(eligible, groups, labels):
    """Assign whole components in rarest-present-label, size and name order."""
    members = defaultdict(list)
    for index in eligible:
        members[groups[index]].append(index)
    counts = {
        group: np.bincount(labels[rows], minlength=5)
        for group, rows in members.items()
    }
    support = np.count_nonzero(np.stack(list(counts.values())), axis=0)
    primary = {
        g: min(np.flatnonzero(c), key=lambda label: (support[label], label))
        for g, c in counts.items()
    }
    volume = np.zeros((4, 5), dtype=int)
    folds = [set() for _ in range(4)]
    for group in sorted(members, key=lambda g: (primary[g], -len(members[g]), g)):
        dest = int(np.argmin(volume[:, primary[group]]))
        folds[dest].update(members[group])
        volume[dest] += counts[group]
    return folds


def verify_roles(records, inventory, groups, labels, idx, fold):
    audit.check(isinstance(records, list) and len(records) in (1, 4),
                "Expected one outer split or four pilot folds")
    pilot = len(records) == 4
    for row in records:
        audit.check(type(row["split"]) is int and type(row["fold"]) is int,
                    "Split and fold must be integers")
    split = records[0]["split"]
    audit.check(0 <= split <= 9 and all(r["split"] == split for r in records),
                "Inconsistent outer split")
    audit.check(not pilot or split == 0, "Pilot uses split zero")
    expected = set(range(4)) if pilot else {split}
    audit.check(expected == {r["fold"] for r in records} == set(fold.tolist()),
                "Incorrect saved fold numbers")
    held_out = audit.outer_test_rows(inventory, split)
    blocked = {groups[i] for i in held_out}
    eligible = {i for i, group in enumerate(groups) if group not in blocked}
    if pilot:
        subsets = four_folds(eligible, groups, labels)
        audit.check(len(eligible) == 5111 and len(set(groups[list(eligible)])) == 47,
                    "Pilot training inventory has changed")
    summaries = {}
    for row in records:
        k = row["fold"]
        train = audit.role_indices(row["train_idx"], len(labels), "train_idx")
        valid = audit.role_indices(row["eval_idx"], len(labels), "eval_idx")
        audit.check(valid == (subsets[k] if pilot else held_out) and train == eligible - valid,
                    f"Fold {k} differs from the registered fitting or scoring role")
        audit.check(valid == set(idx[fold == k].tolist()), f"Incorrect prediction rows in fold {k}")
        fitting, evaluation = list(train), list(valid)
        audit.check(set(labels[fitting]) == set(range(5)), f"Missing fitting class in fold {k}")
        for key in ("sha256", "case_id_raw", "patient_group_conservative"):
            audit.check({inventory[i][key] for i in train}.isdisjoint(inventory[i][key] for i in valid),
                        f"Fold {k} overlaps by {key}")
        audit.check(set(groups[fitting]).isdisjoint(groups[evaluation]), f"Fold {k} overlaps by component")
        summaries[k] = {
            "train_rows": len(train), "eval_rows": len(valid),
            "train_components": len(set(groups[fitting])), "eval_components": len(set(groups[evaluation])),
            "eval_support": np.bincount(labels[evaluation], minlength=5).tolist(),
        }
    return {"outer_split": split, "protocol": "pilot" if pilot else "outer", "folds": summaries}, eligible


def stored_fold_scores(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {(int(row["fold"]), row["method"]): row for row in rows}
    audit.check(len(keyed) == len(rows), "Duplicate by-fold scores")
    return keyed


def check_scores(values, row, name):
    # pandas writes undefined per-subtype recall as an empty CSV cell.
    normalized = {k: ("nan" if value == "" else value) for k, value in row.items()}
    audit.compare_scores(values, normalized, name)


def pilot_gate(methods, correct, folds, stem_labels):
    joint = methods["spatial_joint"]["metrics"]
    reference = max(("spatial_uni", "spatial_conch"), key=lambda m: correct[m].sum())
    single = methods[reference]["metrics"]
    uni = methods["spatial_uni"]["metrics"]
    delta = correct["spatial_joint"].astype(int) - correct[reference]
    fold_deltas = [100 * float(delta[folds == k].mean()) for k in range(4)]
    stems, inverse = np.unique(stem_labels, return_inverse=True)
    stem_delta = np.bincount(inverse, weights=delta) / np.bincount(inverse)
    equal_stem_delta = 100 * float(stem_delta.mean())
    # One percentage point is tested from integer event counts before rounding.
    checks = {
        "five_gain_at_least_one_point": bool(100 * delta.sum() >= len(delta)),
        "macro_at_least_best_single": joint["macro_f1"] >= single["macro_f1"],
        "binary_at_least_best_single": joint["binary"] >= single["binary"],
        "binary_within_one_point_of_spatial_uni": joint["binary"] >= uni["binary"] - 1,
        "malignant_recall_within_two_points_of_spatial_uni":
            joint["malignant_recall"] >= uni["malignant_recall"] - 2,
        "five_gain_in_at_least_two_folds": sum(value > 0 for value in fold_deltas) >= 2,
        "equal_stem_five_at_least_best_single": equal_stem_delta >= 0,
        "five_over_native_h1": bool(correct["spatial_joint"].sum() > correct["native_h1"].sum()),
        "five_over_native_uni": bool(correct["spatial_joint"].sum() > correct["native_uni"].sum()),
    }
    return {
        "eligible": all(checks.values()), "reference": reference,
        "checks": {name: bool(passed) for name, passed in checks.items()},
        "five_delta_points": 100 * float(delta.mean()), "five_net_correct": int(delta.sum()),
        "macro_f1_delta": joint["macro_f1"] - single["macro_f1"],
        "binary_delta_points": joint["binary"] - single["binary"],
        "binary_delta_vs_spatial_uni_points": joint["binary"] - uni["binary"],
        "malignant_recall_delta_vs_spatial_uni_points": joint["malignant_recall"] - uni["malignant_recall"],
        "fold_five_deltas_points": fold_deltas, "equal_stem_five_delta_points": equal_stem_delta,
        "stem_five_deltas_points": dict(zip(stems.tolist(), (100 * stem_delta).tolist())),
    }


def verify(run, manifest, rolefile=None, pixels=None):
    archive, scorefile, foldfile = run / "predictions.npz", run / "scores.csv", run / "by-fold.csv"
    rolefile = rolefile or run / "roles.json"
    inventory = audit.manifest_rows(manifest)
    labels = np.array([audit.FIVE[row["subtype_code"]] for row in inventory])
    groups = audit.components(inventory, pixels)
    records = json.loads(rolefile.read_text())
    scores, fold_scores = audit.read_scores(scorefile), stored_fold_scores(foldfile)
    evidence, correct = {}, {}
    with np.load(archive, allow_pickle=False) as saved:
        idx, fold, truth = (audit.integer_vector(saved[key], key) for key in ("idx", "fold", "y5"))
        audit.check(idx.size > 0 and idx.shape == fold.shape == truth.shape and
                    idx.min() >= 0 and idx.max() < len(labels), "Invalid prediction rows")
        audit.check(np.unique(idx).size == idx.size and np.array_equal(labels[idx], truth),
                    "Repeated index or erroneous truth in prediction archive")
        roles, eligible = verify_roles(records, inventory, groups, labels, idx, fold)
        pilot = roles["protocol"] == "pilot"
        names = set(scores)
        if pilot:
            audit.check(names == PILOT_METHODS, "Incomplete or unexpected pilot methods")
        else:
            required = {"spatial_joint", "spatial_uni", "spatial_conch"} | OUTER_CONTROLS
            audit.check(required <= names <= PILOT_METHODS | OUTER_CONTROLS,
                        "Incomplete matched outer methods or unexpected variant")
        expected_keys = {"idx", "fold", "y5"} | {m + "__" + s for m in names for s in ("pm", "ps", "theta")}
        audit.check(set(saved.files) == expected_keys, "Archive/score method mismatch")
        audit.check(set(fold_scores) == {(k, m) for k in roles["folds"] for m in names},
                    "Missing or unexpected by-fold score rows")
        for name, stated in scores.items():
            route, sub = audit.parse_probabilities(saved, name, len(idx))
            thresholds = np.unique(saved[name + "__theta"]).tolist()
            if name in OUTER_CONTROLS:
                audit.check(len(thresholds) == 1 and
                            np.isclose(thresholds[0], (0.3, 0.4, 0.5, 0.6, 0.7), atol=1e-7, rtol=0).any(),
                            f"Invalid notebook threshold for {name}")
            else:
                audit.check(thresholds == [0.5], f"Fixed gate threshold differs for {name}")
            metrics, matrix = audit.recount(truth, route, sub)
            check_scores(metrics, stated, name)
            correct[name] = truth == np.where(route, 1 + sub, 0)
            by_fold = {}
            for k in sorted(roles["folds"]):
                mask = fold == k
                values, local_matrix = audit.recount(truth[mask], route[mask], sub[mask])
                check_scores(values, fold_scores[k, name], f"fold {k}, {name}")
                by_fold[k] = {"metrics": values, "confusion": local_matrix}
            evidence[name] = {"metrics": metrics, "confusion": matrix, "by_fold": by_fold}
        stem_labels = np.array([inventory[i]["patient_group_conservative"] for i in idx])
        gate = pilot_gate(evidence, correct, fold, stem_labels) if pilot else None
    extras = {}
    if not pilot:
        control_file = run / "control-selection.json"
        control = json.loads(control_file.read_text())
        recorded_folds = control["inner_validation_indices"]
        audit.check(len(recorded_folds) == 4, "Outer control fit does not have four inner folds")
        for number, wanted in enumerate(four_folds(eligible, groups, labels)):
            actual = audit.role_indices(recorded_folds[number], len(labels), "inner validation")
            audit.check(actual == wanted and set(labels[list(eligible - actual)]) == set(range(5)),
                        f"Invalid outer control inner fold {number}")
        extras["control_selection_sha256"] = audit.digest(control_file)
    return {
        "accepted": True, "rows": len(idx), "roles": roles, "gate": gate, "methods": evidence,
        "decoded_pixels_checked": pixels is not None, "pixels_sha256": audit.digest(pixels) if pixels else None,
        "manifest_sha256": audit.MANIFEST_SHA256, "predictions_sha256": audit.digest(archive),
        "scores_sha256": audit.digest(scorefile), "fold_scores_sha256": audit.digest(foldfile),
        "roles_sha256": audit.digest(rolefile), "verifier_sha256": audit.digest(Path(__file__)),
        "recount_source_sha256": audit.digest(Path(audit.__file__)), **extras,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--roles", type=Path)
    parser.add_argument("--pixels", type=Path, help="Decoded RGB identities in canonical manifest order")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(verify(args.run, args.manifest, args.roles, args.pixels), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")
