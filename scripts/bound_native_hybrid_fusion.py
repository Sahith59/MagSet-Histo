"""Hindsight bound for independent, per-field convex blends of two frozen score vectors."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


ARCHIVE_SHA256 = "974cbf353703ba635868674081b75ccbca0be3663aab86462f808cbfd1afe723"
CLASS_NAMES = ("benign", "ductal", "lobular", "mucinous", "papillary")
TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def conch_endpoint(hybrid, uni, uni_weight):
    conch = (hybrid - uni_weight * uni) / (1 - uni_weight)
    require(np.all(np.isfinite(conch)) and conch.min() >= -TOLERANCE and conch.max() <= 1 + TOLERANCE,
            "Recovered CONCH scores lie outside the probability range")
    require(np.allclose(uni_weight * uni + (1 - uni_weight) * conch, hybrid, rtol=0, atol=1e-15),
            "Fixed historical mixture failed reconstruction")
    return conch


def feasible_interval(uni, conch, target, tol):
    """Intersect [0,1] and the affine inequalities p_target(w) >= p_j(w) - tol."""
    low, high = 0., 1.
    for competitor in range(len(uni)):
        if competitor == target:
            continue
        intercept = conch[target] - conch[competitor]
        slope = (uni[target] - uni[competitor]) - intercept
        if slope > 0:
            low = max(low, (-tol - intercept) / slope)
        elif slope < 0:
            high = min(high, (-tol - intercept) / slope)
        elif intercept < -tol:
            return False
    return low <= high


def max_margin_at_crossings(uni, conch, target):
    """Maximize target's margin over all competing lines using every slope-change point."""
    candidates = [0., 1.]
    slopes = uni - conch
    for a, b in combinations(range(len(uni)), 2):
        difference = slopes[a] - slopes[b]
        if difference != 0:
            crossing = (conch[b] - conch[a]) / difference
            if 0. < crossing < 1.:
                candidates.append(crossing)
    w = np.array(candidates)[:, None]
    scores = (1 - w) * conch + w * uni
    others = np.arange(len(uni)) != target
    return float(np.max(scores[:, target] - scores[:, others].max(axis=1)))


def bound(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest == ARCHIVE_SHA256, "Unexpected four-fold archive")
    with np.load(path, allow_pickle=False) as saved:
        truth = saved["y5"]
        require(len(np.unique(saved["idx"])) == len(truth) == 5111 and set(saved["fold"]) == set(range(4)),
                "Unexpected development rows")
        require(np.all(saved["native_h1__theta"] == 0.5) and np.all(saved["native_uni__theta"] == 0.5),
                "Routing threshold differs from 0.5")
        h_pm, h_ps = saved["native_h1__pm"], saved["native_h1__ps"]
        u_pm, u_ps = saved["native_uni__pm"], saved["native_uni__ps"]
    c_pm = conch_endpoint(h_pm, u_pm, .80)
    c_ps = conch_endpoint(h_ps, u_ps, .65)
    for vector in (h_ps, u_ps, c_ps):
        require(vector.shape == (len(truth), 4) and np.allclose(vector.sum(1), 1, rtol=0, atol=TOLERANCE),
                "Subtype probabilities inconsistent")
    malignant = truth > 0
    min_pm, max_pm = np.minimum(u_pm, c_pm), np.maximum(u_pm, c_pm)
    require(np.min(np.abs(np.concatenate((u_pm, c_pm)) - .5)) > TOLERANCE,
            "Routing endpoint requires an exact-threshold tie audit")
    gate = np.where(malignant, max_pm >= .5, min_pm < .5)
    require(np.array_equal(gate, ((u_pm >= .5) == malignant) | ((c_pm >= .5) == malignant)),
            "Gate endpoint check differs")
    typer = np.ones(len(truth), dtype=bool)  # Benign decisions only need a correct route.
    margin = np.empty(malignant.sum())
    for j, i in enumerate(np.flatnonzero(malignant)):
        t = truth[i] - 1
        typer[i] = feasible_interval(u_ps[i], c_ps[i], t, TOLERANCE)
        margin[j] = max_margin_at_crossings(u_ps[i], c_ps[i], t)
    require(np.array_equal(typer[malignant], margin >= -TOLERANCE), "Subtype geometry checks disagree")
    require(np.min(np.abs(margin)) > TOLERANCE, "Near-tied field requires a numeric precision audit")
    possible = gate & typer
    observed_gate = (h_pm >= .5) == malignant
    observed_exact = np.where(h_pm >= .5, h_ps.argmax(1) + 1, 0) == truth
    require(np.all(~observed_exact | possible) and np.all(~observed_gate | gate),
            "Known correct fixed-blend prediction missing from upper bound")
    endpoint_hit = (u_ps.argmax(1) + 1 == truth) | (c_ps.argmax(1) + 1 == truth)
    interior_only = malignant & typer & ~endpoint_hit
    by_class = {}
    for label, name in enumerate(CLASS_NAMES):
        sel = truth == label
        by_class[name] = {"fields": int(sel.sum()), "h1_exact": int(observed_exact[sel].sum()),
                          "gate_feasible": int(gate[sel].sum()), "exact_feasible": int(possible[sel].sum()),
                          "interior_only_subtype_feasible": int(interior_only[sel].sum())}
    exact = int(possible.sum())
    binary = int(gate.sum())
    total = len(truth)
    return {
        "source_predictions_sha256": digest, "fields": total,
        "method": "True-label oracle with separate per-field UNI weights in [0,1] for binary and four-way probabilities",
        "threshold": .5, "subtype_tie_tolerance": TOLERANCE,
        "h1_observed_exact": int(observed_exact.sum()), "h1_observed_binary": int(observed_gate.sum()),
        "upper_bound_exact": exact, "upper_bound_exact_percent": 100 * exact / total,
        "upper_bound_binary": binary, "upper_bound_binary_percent": 100 * binary / total,
        "gap_to_85_percent_exact": (85 * total + 99) // 100 - exact,
        "gap_to_above_96_percent_binary": 96 * total // 100 + 1 - binary,
        "gap_to_above_97_percent_binary": 97 * total // 100 + 1 - binary,
        "true_malignant_fields": int(malignant.sum()), "subtype_feasible_true_malignant": int(typer[malignant].sum()),
        "interior_only_subtype_feasible": int(interior_only.sum()),
        "interior_only_subtype_and_route_feasible": int(np.sum(interior_only & gate)),
        "perfect_gate_and_oracle_subtype_blend_exact": int(typer.sum()),
        "impossible_router_only": int(np.sum(~gate & typer)), "impossible_typer_only": int(np.sum(gate & ~typer)),
        "impossible_both": int(np.sum(~gate & ~typer)),
        "by_true_category": by_class,
        "checks": {"two_independent_subtype_feasibility_masks_agree": True, "h1_success_is_contained": True,
                   "closest_optimal_subtype_margin_to_zero": float(np.min(np.abs(margin))),
                   "closest_binary_endpoint_to_threshold": float(np.min(np.abs(np.concatenate((u_pm, c_pm)) - .5)))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = bound(args.predictions)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Feasible exact {result['upper_bound_exact']}/{result['fields']}; "
          f"binary {result['upper_bound_binary']}/{result['fields']}")


if __name__ == "__main__":
    main()
