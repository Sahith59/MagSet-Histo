"""Two native pathology encoders with decision-specific late fusion for a single field."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def unit_rows(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)


@dataclass
class NativeSpace:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, matrix):
        return cls(matrix.mean(axis=0), np.maximum(matrix.std(axis=0), 1e-6))

    def transform(self, matrix):
        return unit_rows((matrix - self.mean) / self.scale)


@dataclass
class Landmarks:
    directions: np.ndarray
    med_distance: float
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, matrix, groups, labels, zoom):
        """Fitting keys select representative directions. Inference only needs pixel features."""
        bins = pd.DataFrame({"stem": groups, "class": labels, "zoom": zoom})
        centers = [matrix[indices].mean(0) for indices in bins.groupby(["stem","class","zoom"]).indices.values()]
        directions = unit_rows(np.stack(centers))
        distances = 1 - np.clip(directions @ directions.T, -1, 1)
        bandwidth = float(np.median(distances[np.triu_indices(len(directions), 1)]))
        bandwidth = max(bandwidth, 1e-4)
        responses = np.exp(-(1 - np.clip(matrix @ directions.T, -1, 1))/bandwidth)
        return cls(directions, bandwidth, responses.mean(0), np.maximum(responses.std(0), 1e-5))

    def transform(self, matrix):
        responses = np.exp(-(1 - np.clip(matrix @ self.directions.T, -1, 1))/self.med_distance)
        block = unit_rows((responses - self.mean)/self.scale)
        return np.concatenate([matrix, block], axis=1) / np.sqrt(2.0)


def fit_probe(matrix, target, stems):
    _, group_index, group_counts = np.unique(stems, return_inverse=True, return_counts=True)
    class_counts = np.bincount(target)
    weight = 1 / np.sqrt(class_counts[target] * group_counts[group_index])
    weight /= weight.mean()
    model = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000, tol=1e-6)
    model.fit(matrix, target, sample_weight=weight)
    if int(model.n_iter_.max()) >= model.max_iter:
        raise RuntimeError("Probe failed to converge")
    return model


@dataclass
class NativeHeads:
    space: NativeSpace
    gate: LogisticRegression
    subtype: LogisticRegression
    landmarks: Landmarks | None
    nonlinear_subtype: LogisticRegression | None

    @classmethod
    def fit(cls, matrix, y5, groups, zoom, use_landmarks):
        if set(np.unique(y5)) != set(range(5)):
            raise ValueError("Fitting requires benign fields and all four carcinoma types")
        space = NativeSpace.fit(matrix)
        x = space.transform(matrix)
        mal = y5 > 0
        gate = fit_probe(x, mal.astype(int), groups)
        sub = fit_probe(x[mal], y5[mal]-1, groups[mal])
        landmarks, radial = None, None
        if use_landmarks:
            landmarks = Landmarks.fit(x[mal], groups[mal], y5[mal], zoom[mal])
            radial = fit_probe(landmarks.transform(x[mal]), y5[mal]-1, groups[mal])
        return cls(space, gate, sub, landmarks, radial)

    def predict(self, matrix):
        x = self.space.transform(matrix)
        scores = {"linear": self.subtype.predict_proba(x)}
        if self.landmarks is not None:
            scores["landmark"] = self.nonlinear_subtype.predict_proba(self.landmarks.transform(x))
        return self.gate.predict_proba(x)[:,1], scores


def dual_predictions(uni, conch):
    u_gate, u_typers = uni
    c_gate, c_typers = conch
    hybrid_gate = 0.80*u_gate + 0.20*c_gate
    result = {}
    for variant in u_typers:
        u_type, c_type = u_typers[variant], c_typers[variant]
        hybrid_type = 0.65*u_type + 0.35*c_type
        result[f"uni_{variant}"] = (u_gate,u_type)
        result[f"conch_{variant}"] = (c_gate,c_type)
        result[f"hybrid_{variant}"] = (hybrid_gate,hybrid_type)
        result[f"uni_gate_hybrid_{variant}"] = (u_gate,hybrid_type)
    return result


def measure(y, pm, ps, theta):
    route = pm >= theta
    diagnosis = np.where(route, ps.argmax(1)+1, 0)
    malignant = y>0
    correct = diagnosis==y
    pct = lambda v: 100.0*float(v.mean()) if v.size else float("nan")
    return {"five":pct(correct), "binary":pct(route==malignant),
            "macro_f1":f1_score(y, diagnosis, average="macro",labels=list(range(5)),zero_division=0),
            "malignant_recall":pct(route[malignant]), "benign_recall":pct(~route[~malignant]),
            "typing":pct(correct[malignant]), "oracle":pct((ps.argmax(1)+1)[malignant]==y[malignant]),
            **{f"recall_{label}":pct(correct[y==i]) for i,label in enumerate(("DC","LC","MC","PC"),1)}}


def linked_groups(stems, pixel_hash):
    parent = {stem:stem for stem in np.unique(stems)}

    def root(stem):
        while stem != parent[stem]:
            parent[stem] = parent[parent[stem]]
            stem = parent[stem]
        return stem

    seen = {}
    for stem,digest in zip(stems,pixel_hash):
        if digest in seen:
            a,b = sorted((root(seen[digest]),root(stem)))
            parent[b] = a
        else:
            seen[digest] = stem
    return np.asarray([root(stem) for stem in stems])


def balanced_folds(indices, groups, labels, k, require_all_fitting_classes=True):
    # Order mixed-label components by the rarest label they contain.
    table = pd.crosstab(groups[indices],labels[indices]).reindex(columns=range(5), fill_value=0)
    supports = (table>0).sum(axis=0)
    buckets = [[] for _ in range(k)]
    volumes = np.zeros((k,5),dtype=int)
    def primary(stem):
        present = table.columns[table.loc[stem].to_numpy()>0]
        return min(present, key=lambda c: (supports[c], c))
    order = sorted(table.index, key=lambda stem:(primary(stem), -table.loc[stem].sum(), stem))
    for stem in order:
        target = int(np.argmin(volumes[:,primary(stem)]))
        buckets[target].append(stem)
        volumes[target] += table.loc[stem].to_numpy()
    folds = [indices[np.isin(groups[indices], chosen)] for chosen in buckets]
    np.testing.assert_array_equal(np.sort(np.concatenate(folds)),np.sort(indices))
    for held in folds:
        fit = np.setdiff1d(indices,held)
        assert len(held)>0
        if require_all_fitting_classes:
            assert set(labels[fit])==set(range(5))
        assert not set(groups[fit]) & set(groups[held])
    return folds
