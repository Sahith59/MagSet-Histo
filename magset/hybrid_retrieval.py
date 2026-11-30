"""Four-type specimen-balanced retrieval from one field's native reader descriptors."""
import hashlib
import math

import numpy as np


def _readers(uni, conch):
    arrays = {name: np.asarray(x) for name, x in (("uni", uni), ("conch", conch)) if x is not None}
    if not arrays:
        raise ValueError("At least one reader is required")
    n = len(next(iter(arrays.values())))
    for name, matrix in arrays.items():
        if (matrix.ndim != 2 or matrix.shape[1] == 0 or len(matrix) != n
                or matrix.dtype.kind != "f" or not np.isfinite(matrix).all()):
            raise ValueError(f"Invalid or unaligned {name} field descriptors")
    return arrays


def _normalize(x, stats):
    centered = (x - stats["mean"]) / stats["scale"]
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)


def _support_layout(labels, groups, zoom, row_ids):
    """Order the malignant bank by class, stem, zoom and canonical source row."""
    chosen = np.flatnonzero(labels > 0)
    ix = chosen[np.lexsort((row_ids[chosen], zoom[chosen], groups[chosen], labels[chosen]))]
    y, g, z = labels[ix], groups[ix], zoom[ix]
    weights = np.zeros(len(ix), dtype=np.float64)
    layout = []
    bins = []
    for label in range(1, 5):
        stems = np.unique(g[y == label])
        if not len(stems):
            raise ValueError(f"Subtype {label} is missing from the fitting fields")
        per_class = []
        for stem in stems:
            mask = (y == label) & (g == stem)
            zooms = np.unique(z[mask])
            per_stem = []
            for view in zooms:
                rows = np.flatnonzero(mask & (z == view))
                start, stop = int(rows[0]), int(rows[-1]) + 1
                weights[start:stop] = 1 / (4 * len(stems) * len(zooms) * len(rows))
                per_stem.append((start, stop))
                bins.append({"label": label, "stem": str(stem), "zoom": int(view),
                             "start": start, "stop": stop})
            per_class.append(per_stem)
        layout.append(per_class)
    return ix, weights, layout, bins


def fit_retrieval(uni, conch, y5, groups, zoom, *, row_indices=None):
    """Construct a training-only malignant field bank. Pass None to ablate a reader.

    Inputs are aligned fitting rows. When supplied, row_indices identifies these
    rows in the canonical source manifest and is preserved in the fitted bank.
    """
    arrays = _readers(uni, conch)
    n = len(next(iter(arrays.values())))
    y, groups, zoom = np.asarray(y5), np.asarray(groups), np.asarray(zoom)
    if (y.shape != (n,) or y.dtype.kind not in "iu" or not np.all((y >= 0) & (y <= 4))
            or groups.shape != y.shape or zoom.shape != y.shape):
        raise ValueError("Expected aligned labels, specimen groups and fitting magnifications")
    groups = groups.astype(str)
    if np.any(np.isin(groups, ["", "None", "nan"])):
        raise ValueError("Training specimen identifiers must be present")
    view_names = np.char.rstrip(np.char.lower(zoom.astype(str)), "x")
    if not np.isin(view_names, ["40", "100", "200", "400"]).all():
        raise ValueError("Fitting magnifications must be 40, 100, 200 or 400")
    row_ids = np.arange(n) if row_indices is None else np.asarray(row_indices)
    if (row_ids.shape != y.shape or row_ids.dtype.kind not in "iu" or np.any(row_ids < 0)
            or len(np.unique(row_ids)) != n):
        raise ValueError("Expected unique nonnegative source indices for every fitting field")
    ix, weights, layout, bins = _support_layout(y, groups, view_names.astype(int), row_ids)
    directions, stats = [], {}
    for name, matrix in arrays.items():
        bank = np.asarray(matrix[ix], dtype=np.float64)
        mean = np.dot(weights, bank)
        centered = bank - mean
        variance = np.dot(weights, centered * centered)
        stats[name] = {"mean": mean, "scale": np.maximum(np.sqrt(variance), 1e-6)}
        directions.append(_normalize(bank, stats[name]))
    bank_ids = np.asarray(row_ids[ix], dtype="<i8")
    receipt = {
        "row_index_space": "caller" if row_indices is not None else "fit_input",
        "bank_rows": len(bank_ids),
        "bank_indices_sha256": hashlib.sha256(bank_ids.tobytes(order="C")).hexdigest(),
        "subtype_fields": [int(np.sum(y[ix] == label)) for label in range(1, 5)],
        "subtype_stems": [len(s) for s in layout],
        "readers": list(arrays), "bins": bins,
        "field_top_fraction": .25, "max_zoom_scores_per_stem": 2, "softmax_temperature": .1,
    }
    return {"format_version": 1, "normalizers": stats, "layout": layout, "bank_row_indices": bank_ids,
            "bank": np.concatenate(directions, axis=1) / math.sqrt(len(arrays)), "receipt": receipt}


def _top_quartile(scores):
    """Exact mean of the highest quarter of field mass, including a fractional boundary."""
    count = scores.shape[1]
    mass = .25 * count
    k = math.ceil(mass)
    top = np.partition(scores, count - k, axis=1)[:, count - k:]
    return (top.sum(axis=1) - (k - mass) * top[:, 0]) / mass


def _class_scores(similarity, layout):
    columns = []
    for class_layout in layout:
        stems = []
        for stem_bins in class_layout:
            views = np.column_stack([_top_quartile(similarity[:, a:b]) for a, b in stem_bins])
            k = min(2, views.shape[1])
            selected = np.partition(views, views.shape[1] - k, axis=1)[:, -k:]
            stems.append(selected.mean(axis=1))
        columns.append(np.stack(stems, axis=1).mean(axis=1))
    return np.column_stack(columns)


def predict_retrieval(model, uni, conch):
    """Predict conditional DC/LC/MC/PC scores from the query field's pixel descriptors only."""
    arrays = _readers(uni, conch)
    stats = model["normalizers"]
    if model["format_version"] != 1 or set(arrays) != set(stats):
        raise ValueError("Model version or active image readers differ from the fitting setup")
    for name, matrix in arrays.items():
        if matrix.shape[1] != len(stats[name]["mean"]):
            raise ValueError(f"Query {name} descriptor width differs from the fitting setup")
    n = len(next(iter(arrays.values())))
    result = np.empty((n, 4), dtype=np.float64)
    for start in range(0, n, 128):
        part = slice(start, start + 128)
        directions = [_normalize(arrays[name][part], stats[name]) for name in model["receipt"]["readers"]]
        query = np.concatenate(directions, axis=1) / math.sqrt(len(arrays))
        similarity = np.dot(query, model["bank"].T)
        scores = _class_scores(similarity, model["layout"]) / .1
        probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
        result[part] = probabilities / probabilities.sum(axis=1, keepdims=True)
    return result
