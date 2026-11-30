"""Export aggregate evidence from the signed four-fold comparison without exposing specimen records."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def case_recipe_pairs(folder, inventory):
    receipt_path = folder / "receipt.json"
    if digest(receipt_path) != "111e51d22c339cb065e6790759ce78150c9a280cc26f7a93f8077e747bd3b059":
        raise ValueError("Unexpected case-first diagnostic receipt")
    receipt = json.loads(receipt_path.read_text())
    if digest(folder / "predictions.npz") != receipt["predictions_sha256"]:
        raise ValueError("Case diagnostic predictions changed")
    report = []
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        field_rows = inventory.iloc[z["photo_idx"]]
        case_stems = field_rows[["case_id_raw", "patient_group_conservative"]].drop_duplicates().set_index("case_id_raw")
        per_case = case_stems.loc[z["case_id"], "patient_group_conservative"].to_numpy()
        endpoints = (
            ("one_photo", z["photo_truth"], z["h1_photo_label"], z["casefirst_photo_label"],
             field_rows.patient_group_conservative.to_numpy()),
            ("whole_case_all_zooms", z["case_truth"], z["h1_case_mask_label"][:, -1],
             z["casefirst_case_mask_label"][:, -1], per_case),
        )
        for key, truth, hybrid, historical, stems in endpoints:
            _, inverse, sizes = np.unique(stems, return_inverse=True, return_counts=True)
            rng = np.random.default_rng(20261130)
            draws = rng.multinomial(len(sizes), np.repeat(1/len(sizes), len(sizes)), size=5000)
            for metric, y, a, b in (("five", truth, hybrid, historical),
                                    ("binary", truth > 0, hybrid > 0, historical > 0)):
                diff = (a == y).astype(int) - (b == y).astype(int)
                totals = np.bincount(inverse, weights=diff, minlength=len(sizes)).astype(np.int64)
                bounds = np.quantile(100 * (draws @ totals) / (draws @ sizes), [.025, .975])
                report.append(dict(endpoint=key, metric=metric, observations=len(truth), stems=len(sizes),
                                   h1_gained=int((diff > 0).sum()), h1_lost=int((diff < 0).sum()),
                                   h1_net=int(diff.sum()), h1_delta_points=100*diff.mean(),
                                   lower_95=bounds[0], upper_95=bounds[1]))
    return report


def export(root, manifest, out):
    verified = root / "verified"
    decision = json.loads((verified / "decision.json").read_text())
    if not decision["accepted"] or decision["manifest_sha256"] != digest(manifest):
        raise ValueError("Unexpected decision receipt or inventory")
    scores = pd.read_csv(verified / "scores.csv")
    methods = list(scores.method)
    labels, indices = [], []
    predictions = {name: [] for name in methods}
    for fold in decision["fold_evidence"]:
        path = root / f"fold-{fold['fold']}" / "predictions.npz"
        if digest(path) != fold["predictions_sha256"]:
            raise ValueError("A saved fold changed after verification")
        with np.load(path, allow_pickle=False) as archive:
            labels.extend(archive["y5"])
            indices.extend(archive["idx"])
            for name in methods:
                route = archive[name + "__pm"] >= .5
                final = np.where(route, archive[name + "__ps"].argmax(1) + 1, 0)
                predictions[name].extend(final)
    y, idx = np.array(labels), np.array(indices)
    if len(y) != len(np.unique(idx)) or len(y) != 5111:
        raise ValueError("Expected each development field exactly once")
    inventory = pd.read_csv(manifest).sort_values("relative_path", ignore_index=True)
    rows = inventory.iloc[idx]
    stems, group_num, sizes = np.unique(rows.patient_group_conservative, return_inverse=True, return_counts=True)
    predictions = {name: np.asarray(pred) for name, pred in predictions.items()}
    exact = {name: pred == y for name, pred in predictions.items()}
    binary = {name: (pred > 0) == (y > 0) for name, pred in predictions.items()}
    for name in methods:
        matrix = np.bincount(5*y + predictions[name], minlength=25).reshape(5,5)
        np.testing.assert_array_equal(matrix, decision["confusion_matrices"][name])
    scores["five_correct"] = [int(exact[name].sum()) for name in methods]
    scores["binary_correct"] = [int(binary[name].sum()) for name in methods]
    for col in ("five", "binary"):
        np.testing.assert_allclose(scores[col], scores[col + "_correct"] * 100 / len(y), atol=1e-10, rtol=0)
    scores["evaluated_fields"] = len(y)
    ref = "native_h1"
    ret = "retrieval_joint"
    lobular = y == 2
    lc_stems = [(y == 2) & (group_num == g) for g in np.unique(group_num[lobular])]
    summary = {
        "scope": "Four fixed held development folds; one decision per photo",
        "fields": len(y), "linked_groups": len(stems), "qualified_joint_method": decision["selected"],
        "control_and_joint_opportunities": methods,
        "registered_decision_receipt_sha256": digest(verified / "decision.json"),
        "registered_checks": decision["candidates"], "role_sizes": decision["roles"],
        "confusion_matrices_true_rows": decision["confusion_matrices"],
        "class_order": ["benign", "ductal", "lobular", "mucinous", "papillary"],
        "retrieval_lobular_calls": int(np.sum(predictions[ret] == 2)),
        "retrieval_lobular_correct": int(np.sum(exact[ret] & lobular)),
        "lobular_stems_sorted_by_size": sorted(
            ({"fields": int(mask.sum()), "retrieval_correct": int(exact[ret][mask].sum()),
              "h1_correct": int(exact[ref][mask].sum())} for mask in lc_stems), key=lambda x: x["fields"]),
        "hindsight_correct_if_any_of_reference_or_four_joint_final_labels_is_correct": int(
            np.logical_or.reduce([exact[ref], *(exact[n] for n in methods if n.endswith("_joint"))]).sum()),
        "new_original_test_predictions": 0 if decision["selected"] is None else "see separate follow-up",
    }
    # A descriptive interval for the numerically leading control on these reused development folds.
    control = max((n for n in methods if n.endswith(("_uni", "_conch"))), key=lambda n: exact[n].sum())
    rng = np.random.default_rng(20261130)
    draws = rng.multinomial(len(stems), np.repeat(1/len(stems), len(stems)), size=5000)
    summary["highest_exact_control"] = control
    for metric, values in (("five", exact), ("binary", binary)):
        diffs = values[control].astype(int) - values[ref].astype(int)
        totals = np.bincount(group_num, weights=diffs, minlength=len(stems)).astype(np.int64)
        deltas = 100 * (draws @ totals) / (draws @ sizes)
        summary[metric + "_highest_control_vs_h1"] = {
            "net": int(diffs.sum()), "gain": int((diffs > 0).sum()), "loss": int((diffs < 0).sum()),
            "delta_points": float(100*diffs.mean()),
            "descriptive_paired_stem_95pct_points": np.quantile(deltas, [.025, .975]).tolist(),
        }
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "scores.csv", index=False)
    for name in ("by-fold.csv", "paired.csv"):
        with (verified / name).open(newline="") as stream, (out / name).open("w", newline="") as target:
            csv.writer(target, lineterminator="\n").writerows(csv.reader(stream))
    (out / "decision-and-errors.json").write_text(json.dumps(summary, indent=2) + "\n")
    case_folder = root / "case-unit/results"
    if case_folder.is_dir():
        pd.DataFrame(case_recipe_pairs(case_folder, inventory)).to_csv(out / "case-recipe-paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    export(args.root, args.manifest, args.output)
