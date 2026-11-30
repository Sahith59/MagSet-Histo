"""Recount the locked native H1 image predictions on four held-out development folds."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


PREDICTION_HASH = "974cbf353703ba635868674081b75ccbca0be3663aab86462f808cbfd1afe723"
MANIFEST_HASH = "958893f923a745220fac66f19656bcdbfb38996f70ef8044e1349619f4102e31"
NAMES = ("benign", "ductal", "lobular", "mucinous", "papillary")
LABELS = dict(A=0, F=0, PT=0, TA=0, DC=1, LC=2, MC=3, PC=4)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_development(predictions, manifest):
    for path, expected in ((predictions, PREDICTION_HASH), (manifest, MANIFEST_HASH)):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Source digest mismatch for {path}")
    with manifest.open(newline="") as stream:
        inventory = sorted(csv.DictReader(stream), key=lambda r: r["relative_path"])
    with np.load(predictions, allow_pickle=False) as archive:
        idx, folds, truth = (archive[key] for key in ("idx", "fold", "y5"))
        pm, ps, threshold = (archive["native_h1__" + key] for key in ("pm", "ps", "theta"))
    require(len(set(idx)) == len(idx) == 5111 and idx.min() >= 0 and idx.max() < len(inventory), "Invalid rows")
    rows = [inventory[i] for i in idx]
    require(np.array_equal(truth, [LABELS[row["subtype_code"]] for row in rows]), "Manifest label mismatch")
    groups = np.array([row["patient_group_conservative"] for row in rows])
    zooms = np.array([int(row["magnification"]) for row in rows])
    require(len(set(groups)) == 47 and set(folds) == {0, 1, 2, 3}, "Unexpected role counts")
    require(all(len(set(folds[groups == group])) == 1 for group in set(groups)), "Stem crosses folds")
    require(pm.shape == threshold.shape == truth.shape and ps.shape == (len(truth), 4), "Invalid dimensions")
    require(np.all(threshold == 0.5) and np.all((pm >= 0) & (pm <= 1)) and
            np.all((ps >= 0) & (ps <= 1)) and np.allclose(ps.sum(1), 1, rtol=0, atol=1e-6),
            "Unexpected probabilities or thresholds")
    return truth, pm >= threshold, ps.argmax(axis=1) + 1, groups, zooms


def count_budget(truth, route, subtype, groups):
    malignant = truth > 0
    predicted = np.where(route, subtype, 0)
    oracle_gate = np.where(malignant, subtype, 0)
    oracle_type = np.where(route & malignant, truth, predicted)
    matrix = np.bincount(5 * truth + predicted, minlength=25).reshape(5, 5)
    typed_wrong = malignant & route & (subtype != truth)
    gate_wrong = malignant != route
    exact = int(np.count_nonzero(predicted == truth))
    binary = int(np.count_nonzero(~gate_wrong))
    perfect_gate = int(np.count_nonzero(oracle_gate == truth))
    perfect_type = int(np.count_nonzero(oracle_type == truth))
    n = len(truth)
    target = (85 * n + 99) // 100
    require(exact == np.trace(matrix) and n - exact == gate_wrong.sum() + typed_wrong.sum(), "Error partition")
    require(perfect_type == binary == exact + typed_wrong.sum(), "Perfect-typer recount")
    require(perfect_gate == exact + np.sum(~malignant & route) + np.sum(malignant & ~route & (subtype == truth)),
            "Perfect-router recount")
    require(perfect_gate == np.sum(~malignant) + np.sum(malignant & (subtype == truth)), "Oracle subtype denominator")
    require(100 * (target - 1) < 85 * n <= 100 * target, "Exact target rounding")
    correct_all_lobular = int(np.sum((predicted == truth) | (truth == 2)))
    correct_gate_and_lobular = int(np.sum((oracle_gate == truth) | (truth == 2)))
    class_rows = []
    for label, name in enumerate(NAMES):
        mask = truth == label
        counts = matrix[label]
        class_rows.append({
            "true_label": name, "fields": int(counts.sum()), "distinct_stems": len(set(groups[mask])),
            **{f"pred_{s}": int(counts[j]) for j, s in enumerate(NAMES)},
            "wrong_route": int(np.sum(mask & gate_wrong)),
            "wrong_type_after_correct_malignant_route": int(np.sum(mask & typed_wrong)),
            "false_benign_with_correct_subtype_argmax": int(np.sum(mask & malignant & ~route & (subtype == truth))),
            "false_benign_with_wrong_subtype_argmax": int(np.sum(mask & malignant & ~route & (subtype != truth))),
            "correct_with_perfect_router": int(np.sum(mask & (oracle_gate == truth))),
            "correct_with_perfect_subtype_among_passed_malignancies": int(np.sum(mask & (oracle_type == truth))),
        })
    scenarios = []
    for name, score, count_needed in (
        ("observed_five_category", exact, target),
        ("perfect_router_fixed_four_way_argmax", perfect_gate, target),
        ("observed_router_perfect_subtype_on_passed_true_malignant", perfect_type, target),
        ("correct_all_true_lobular_fields_other_predictions_fixed", correct_all_lobular, target),
        ("perfect_router_and_correct_all_true_lobular_fields", correct_gate_and_lobular, target),
        ("observed_binary_for_strictly_above_96_percent", binary, 96 * n // 100 + 1),
        ("observed_binary_for_strictly_above_97_percent", binary, 97 * n // 100 + 1),
    ):
        scenarios.append({"scenario": name, "fields": n, "correct": score, "accuracy_percent": round(100 * score / n, 6),
                          "target_correct": count_needed, "more_correct_needed": max(count_needed - score, 0)})
    return class_rows, scenarios


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    truth, route, subtype, groups, zooms = read_development(args.predictions, args.manifest)
    class_rows, scenarios = count_budget(truth, route, subtype, groups)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "native-h1-error-counts-by-class.csv", class_rows)
    write_rows(args.output_dir / "native-h1-error-budget.csv", scenarios)
    predicted = np.where(route, subtype, 0)
    print("Zoom, fields, exact, binary, wrong subtype after a correct malignant route")
    for zoom in sorted(set(zooms)):
        mask = zooms == zoom
        print(zoom, int(mask.sum()), int(np.sum(mask & (predicted == truth))),
              int(np.sum(mask & (route == (truth > 0)))),
              int(np.sum(mask & route & (truth > 0) & (subtype != truth))))
    print("Source and recount checks passed.")


if __name__ == "__main__":
    main()
