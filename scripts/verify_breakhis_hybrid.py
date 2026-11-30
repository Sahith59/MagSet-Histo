#!/usr/bin/env python3
"""Recount one BreakHis pilot or outer-split archive from its saved probabilities."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


MANIFEST_SHA256 = "958893f923a745220fac66f19656bcdbfb38996f70ef8044e1349619f4102e31"
SUBTYPES = ("DC", "LC", "MC", "PC")
FIVE = {"A": 0, "F": 0, "PT": 0, "TA": 0, **dict(zip(SUBTYPES, range(1, 5)))}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def integer_vector(array, name):
    check(array.ndim == 1 and array.dtype.kind in "iu", f"Invalid integer vector {name}")
    return array


def percent(count, total):
    return 100 * count / total if total else None


def recount(truth, malignant, subtype):
    """Rows of the contingency table are truth labels; columns are the routed prediction."""
    predicted = np.where(malignant, 1 + subtype, 0)
    matrix = np.bincount(5 * truth.astype(np.int64) + predicted, minlength=25).reshape(5, 5)
    support = matrix.sum(axis=1)
    correct = matrix.diagonal()
    malignant_total = support[1:].sum()
    sensitivity_count = matrix[1:, 1:].sum()
    f1_denom = support + matrix.sum(axis=0)
    f1 = np.divide(2 * correct, f1_denom, out=np.zeros(5), where=f1_denom > 0)
    values = {
        "five": percent(correct.sum(), len(truth)),
        "binary": percent(correct[0] + sensitivity_count, len(truth)),
        "macro_f1": float(f1.mean()),
        "malignant_recall": percent(sensitivity_count, malignant_total),
        "benign_recall": percent(correct[0], support[0]),
        "typing": percent(correct[1:].sum(), malignant_total),
        "oracle": percent(np.count_nonzero((truth > 0) & (subtype + 1 == truth)), malignant_total),
    }
    for label, code in enumerate(SUBTYPES, 1):
        values["recall_" + code] = percent(correct[label], support[label])
    return values, matrix.tolist()


def parse_probabilities(saved, method, n):
    pm, ps, theta = (np.asarray(saved[f"{method}__{name}"]) for name in ("pm", "ps", "theta"))
    check(pm.shape == (n,) and ps.shape == (n, 4) and theta.shape in ((), (n,)),
          f"{method} array dimensions")
    for array in (pm, ps, theta):
        check(array.dtype.kind in "fiu" and np.all(np.isfinite(array)) and
              np.all((array >= 0) & (array <= 1)), f"{method} probability range")
    check(np.allclose(ps.sum(axis=1), 1, rtol=0, atol=2e-6), f"{method} subtype normalization")
    return pm >= theta, ps.argmax(axis=1)


def check_hybrid_predictions(saved, scores):
    """Verify that probabilities really use both registered readers in each available hybrid."""
    verified = []
    for method in scores:
        if not method.startswith("hybrid_"):
            continue
        variant = method[len("hybrid_"):]
        uni, conch = "uni_" + variant, "conch_" + variant
        check(uni in scores and conch in scores, f"Missing single-reader controls for {method}")
        for suffix, weight in (("__pm", 0.8), ("__ps", 0.65)):
            a, b = saved[uni + suffix].astype(np.float64), saved[conch + suffix].astype(np.float64)
            mixed = weight * a + (1 - weight) * b
            check(np.allclose(mixed, saved[method + suffix], rtol=0, atol=2e-7),
                  f"{method} probabilities differ from the prescribed blend for {suffix}")
        swap = "uni_gate_" + method
        if swap in scores:
            check(np.array_equal(saved[swap + "__pm"], saved[uni + "__pm"]) and
                  np.array_equal(saved[swap + "__ps"], saved[method + "__ps"]),
                  f"{swap} changes more than the router")
        for name in (uni, conch, method, swap):
            if name in scores:
                check(np.all(saved[name + "__theta"] == 0.5), f"{name} fixed threshold differs")
        verified.append(method)
    return verified


def read_scores(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(rows and all(r.get("method") for r in rows), "Missing score rows")
    scores = {r["method"]: r for r in rows}
    check(len(scores) == len(rows), "Duplicate score rows")
    return scores


def compare_scores(actual, stated, method):
    for key, value in actual.items():
        observed = float(stated[key])
        if value is None:
            check(np.isnan(observed), f"{method}.{key} should be undefined")
        else:
            check(np.isclose(value, observed, rtol=0, atol=1e-6),
                  f"{method}.{key}: recount {value}, stored {observed}")


def manifest_rows(path):
    check(digest(path) == MANIFEST_SHA256, "Unexpected BreakHis inventory digest")
    with path.open(newline="") as stream:
        return sorted(csv.DictReader(stream), key=lambda row: row["relative_path"])


def outer_test_rows(inventory, split):
    quotas = {"A": 1, "F": 3, "PT": 1, "TA": 2, "DC": 10, "LC": 2, "MC": 2, "PC": 2}
    classes_by_id = defaultdict(set)
    for row in inventory:
        classes_by_id[row["case_id_raw"]].add(row["subtype_code"])
    class_sizes = Counter(sub for subtypes in classes_by_id.values() for sub in subtypes)
    primary = {key: min(subtypes, key=lambda sub: (class_sizes[sub], sub))
               for key, subtypes in classes_by_id.items()}
    rng = np.random.RandomState(split)
    held_ids = set()
    for sub in sorted(quotas):
        candidates = sorted(key for key, value in primary.items() if value == sub)
        rng.shuffle(candidates)
        held_ids.update(candidates[:quotas[sub]])
    return {i for i, row in enumerate(inventory) if row["case_id_raw"] in held_ids}


def components(inventory, pixels):
    """Join specimen stems linked by the same decoded RGB identity, transitively."""
    stems = [row["patient_group_conservative"] for row in inventory]
    if pixels is None:
        return np.array(stems)
    with np.load(pixels, allow_pickle=False) as saved:
        paths = np.asarray(saved["paths"]).astype(str)
        hashes = np.asarray(saved["pixels"]).astype(str)
    check(np.array_equal(paths, [row["relative_path"] for row in inventory]), "Pixel manifest order differs")
    check(hashes.shape == paths.shape and all(len(h) == 64 and set(h) <= set("0123456789abcdef")
                                              for h in hashes), "Invalid decoded pixel hashes")
    parents = {stem: stem for stem in stems}

    def root(stem):
        while parents[stem] != stem:
            stem = parents[stem]
        return stem

    first = {}
    for stem, identity in zip(stems, hashes):
        a, b = root(stem), root(first.setdefault(identity, stem))
        parents[max(a, b)] = min(a, b)
    return np.array([root(stem) for stem in stems])


def pilot_eval_rows(eligible, groups, truth):
    by_group = defaultdict(list)
    for i in eligible:
        by_group[groups[i]].append(i)
    by_class = defaultdict(list)
    for group, members in by_group.items():
        labels = np.unique(truth[members])
        check(len(labels) == 1, "Pilot contains a mixed-target component; assignment requires review")
        by_class[int(labels[0])].append((group, members))
    folds = [set(), set()]
    for group_sets in by_class.values():
        counts = [0, 0]
        for group, members in sorted(group_sets, key=lambda pair: (-len(pair[1]), pair[0])):
            dest = int(counts[1] < counts[0])
            folds[dest].update(members)
            counts[dest] += len(members)
    return folds


def role_indices(values, n, name):
    arr = integer_vector(np.asarray(values), name)
    check(arr.size > 0 and arr.min() >= 0 and arr.max() < n, f"Invalid {name} range")
    result = set(arr.tolist())
    check(len(result) == len(arr), f"Duplicate {name} entries")
    return result


def verify_roles(records, inventory, groups, truth, idx, fold):
    check(isinstance(records, list) and len(records) in (1, 2), "Expected two pilot folds or one outer split")
    pilot = len(records) == 2
    splits = {r["split"] for r in records}
    check(len(splits) == 1, "Run spans unexpected outer splits")
    split = splits.pop()
    check(type(split) is int and 0 <= split <= 9 and (not pilot or split == 0), "Invalid outer split")
    fold_ids = {r["fold"] for r in records}
    check(fold_ids == ({0, 1} if pilot else {split}) and fold_ids == set(fold.tolist()),
          "Role fold labels differ from expected and predicted labels")
    outer_eval = outer_test_rows(inventory, split)
    blocked = {groups[i] for i in outer_eval}
    eligible = {i for i, group in enumerate(groups) if group not in blocked}
    eval_sets = pilot_eval_rows(eligible, groups, truth) if pilot else None
    summaries = {}
    for record in records:
        k = record["fold"]
        train = role_indices(record["train_idx"], len(inventory), "train_idx")
        evaluate = role_indices(record["eval_idx"], len(inventory), "eval_idx")
        expected_eval = eval_sets[k] if pilot else outer_eval
        expected_train = eligible - expected_eval
        check(evaluate == expected_eval and train == expected_train, f"Fold {k} differs from prescribed roles")
        check(evaluate == set(idx[fold == k].tolist()), f"Fold {k} archive omits or adds predictions")
        check(set(truth[list(train)].tolist()) == set(range(5)), f"Fold {k} lacks a training class")
        for field in ("case_id_raw", "patient_group_conservative", "sha256"):
            a = {inventory[i][field] for i in train}
            b = {inventory[i][field] for i in evaluate}
            check(a.isdisjoint(b), f"Fold {k} overlaps by {field}")
        train_groups = {groups[i] for i in train}
        eval_groups = {groups[i] for i in evaluate}
        check(train_groups.isdisjoint(eval_groups), f"Fold {k} overlaps by component")
        summaries[k] = {"train_rows": len(train), "eval_rows": len(evaluate),
                        "train_components": len(train_groups), "eval_components": len(eval_groups)}
    return {"outer_split": split, "protocol": "pilot" if pilot else "outer", "folds": summaries}


def verify(run, manifest, rolefile=None, pixels=None):
    archive = run / "predictions.npz"
    scorefile = run / "scores.csv"
    inventory = manifest_rows(manifest)
    manifest_y = np.array([FIVE[row["subtype_code"]] for row in inventory])
    rolefile = rolefile or run / "roles.json"
    records = json.loads(rolefile.read_text())
    groups = components(inventory, pixels)
    scores = read_scores(scorefile)
    evidence = {}
    with np.load(archive, allow_pickle=False) as saved:
        idx, fold, truth = (integer_vector(saved[k], k) for k in ("idx", "fold", "y5"))
        check(len(idx) > 0 and idx.shape == fold.shape == truth.shape, "Prediction row shape")
        check(idx.min() >= 0 and idx.max() < len(inventory), "Prediction indices outside manifest")
        check(np.unique(idx).size == idx.size, "Duplicate prediction row in this run")
        check(np.array_equal(truth, manifest_y[idx]), "Saved labels differ from manifest")
        roles = verify_roles(records, inventory, groups, manifest_y, idx, fold)
        for suffix in ("__pm", "__ps", "__theta"):
            methods = {k[:-len(suffix)] for k in saved.files if k.endswith(suffix)}
            check(methods == set(scores), f"Method names differ between scores and archive for {suffix}")
        checked_blends = check_hybrid_predictions(saved, scores)
        for method, stated in scores.items():
            malignant, subtype = parse_probabilities(saved, method, len(idx))
            metrics, matrix = recount(truth, malignant, subtype)
            compare_scores(metrics, stated, method)
            by_fold = {}
            for k in np.unique(fold):
                sel = fold == k
                by_fold[int(k)] = recount(truth[sel], malignant[sel], subtype[sel])[0]
            evidence[method] = {"metrics": metrics, "confusion": matrix, "by_fold": by_fold}
    return {
        "accepted": True, "rows": len(idx), "roles": roles, "roles_sha256": digest(rolefile),
        "verified_blends": checked_blends,
        "pixels_sha256": digest(pixels) if pixels else None,
        "predictions_sha256": digest(archive), "scores_sha256": digest(scorefile),
        "manifest_sha256": MANIFEST_SHA256, "verifier_sha256": digest(Path(__file__)),
        "methods": evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--roles", type=Path, help="Defaults to RUN/roles.json")
    parser.add_argument("--pixels", type=Path, help="Decoded RGB identity archive in canonical manifest order")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(args.run, args.manifest, args.roles, args.pixels), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
