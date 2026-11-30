"""Compare individual field decisions with case pooling of the same native-H1 OOF scores."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


MANIFEST_SHA = '958893f923a745220fac66f19656bcdbfb38996f70ef8044e1349619f4102e31'
SCORES_SHA = '974cbf353703ba635868674081b75ccbca0be3663aab86462f808cbfd1afe723'
LABELS = {'A': 0, 'F': 0, 'PT': 0, 'TA': 0, 'DC': 1, 'LC': 2, 'MC': 3, 'PC': 4}
ZOOMS = {40, 100, 200, 400}


def require_hash(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected source digest for {path.name}')


def routed(pm, ps):
    return np.where(pm >= 0.5, 1 + np.argmax(ps, axis=-1), 0)


def summarize(manifest, scores, role_dir):
    require_hash(manifest, MANIFEST_SHA)
    require_hash(scores, SCORES_SHA)
    with manifest.open(newline='') as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row['relative_path'])
    with np.load(scores, allow_pickle=False) as archive:
        idx, folds, truth = (archive[k] for k in ('idx', 'fold', 'y5'))
        pm, ps, theta = (archive['native_h1__' + k] for k in ('pm', 'ps', 'theta'))
    if len(np.unique(idx)) != len(idx) or not np.all(theta == 0.5):
        raise ValueError('Unexpected duplicate field or routing threshold')
    if not (np.all((pm >= 0) & (pm <= 1)) and np.all((ps >= 0) & (ps <= 1)) and np.allclose(ps.sum(axis=1), 1)):
        raise ValueError('Invalid saved probabilities')
    for fold in range(4):
        role, = json.loads((role_dir/f'fold-{fold}'/'roles.json').read_text())
        expected = set(role['eval_idx'])
        if role['fold'] != fold or role['split'] != 0 or expected != set(idx[folds == fold]):
            raise ValueError('Unexpected development field membership')
        train_stems = {rows[i]['patient_group_conservative'] for i in role['train_idx']}
        if train_stems & {rows[i]['patient_group_conservative'] for i in expected}:
            raise ValueError('A specimen stem crossed the development role boundary')

    # No label is used to assign a field to a bag or a magnification.
    bags = defaultdict(list)
    for position, i in enumerate(idx):
        bags[rows[i]['case_id_raw']].append(position)
    case_rates, zoom_rates, pooled_hits, field_hits = [], [], [], []
    mixed_ids = mixed_fields = missing_zoom = 0
    retained_stems = set()
    for positions in bags.values():
        group = np.asarray(positions)
        if len(np.unique(folds[group])) != 1:
            raise ValueError('A raw identifier crosses held-out folds')
        labels = [LABELS[rows[i]['subtype_code']] for i in idx[group]]
        np.testing.assert_array_equal(labels, truth[group])
        if len(set(labels)) != 1:
            mixed_ids += 1
            mixed_fields += len(group)
            continue
        target = labels[0]
        retained_stems.update(rows[i]['patient_group_conservative'] for i in idx[group])
        zoom = np.asarray([int(rows[i]['magnification']) for i in idx[group]])
        active = np.unique(zoom)
        if not set(active) <= ZOOMS:
            raise ValueError('Unexpected magnification')
        missing_zoom += int(set(active) != ZOOMS)
        gate = np.mean([pm[group[zoom == z]].mean() for z in active])
        typer = np.mean([ps[group[zoom == z]].mean(axis=0) for z in active], axis=0)
        label = routed(gate, typer)
        pooled_hits.append([label == target, (label > 0) == (target > 0)])
        labels_field = routed(pm[group], ps[group])
        hits = np.column_stack([labels_field == target, (labels_field > 0) == (target > 0)])
        field_hits.append(hits)
        case_rates.append(hits.mean(axis=0))
        zoom_rates.append(np.mean([hits[zoom == z].mean(axis=0) for z in active], axis=0))

    all_fields = np.vstack(field_hits)
    methods = [('single_field', 'uniform_field', all_fields, True),
               ('single_field', 'uniform_case_then_field', case_rates, False),
               ('single_field', 'uniform_case_then_zoom_then_field', zoom_rates, False),
               ('pooled_probabilities', 'uniform_case_then_zoom', pooled_hits, True)]
    result = []
    for decision, weighting, values, integer_counts in methods:
        values = np.asarray(values)
        result.append(dict(decision=decision, weighting=weighting, fields=len(all_fields),
                           raw_cases=len(case_rates), conservative_stems=len(retained_stems),
                           mixed_cases_quarantined=mixed_ids, mixed_fields_quarantined=mixed_fields,
                           cases_missing_a_zoom=missing_zoom,
                           exact_correct=int(values[:, 0].sum()) if integer_counts else '',
                           binary_correct=int(values[:, 1].sum()) if integer_counts else '',
                           denominator=len(values) if integer_counts else '',
                           exact_percent=f'{100 * values[:, 0].mean():.6f}',
                           binary_percent=f'{100 * values[:, 1].mean():.6f}'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('manifest', 'scores', 'role-dir', 'out'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.manifest, args.scores, args.role_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == '__main__':
    main()
