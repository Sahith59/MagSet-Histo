"""Two-stage BreakHis SVM components using stage-local preprocessing and equal specimen weights."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax
from sklearn.svm import SVC

from magset.image_hybrid import NativeSpace


def class_stem_weights(labels, groups):
    """Every class has equal mass. Specimens within that class have equal mass."""
    weights = np.empty(len(labels), dtype=np.float64)
    classes = np.unique(labels)
    for label in classes:
        selected = labels == label
        _, index, counts = np.unique(groups[selected], return_inverse=True, return_counts=True)
        weights[selected] = len(labels) / (len(classes) * len(counts) * counts[index])
    return weights


def _blocks(blocks):
    arrays = tuple(np.asarray(block) for block in blocks)
    if not arrays or any(a.ndim != 2 or not len(a) or a.shape[1] == 0 or len(a) != len(arrays[0])
                         or a.dtype.kind != "f" or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Every reader block must contain finite, aligned field descriptors")
    return arrays


def _join(arrays, normalizers):
    if len(arrays) != len(normalizers) or any(a.shape[1] != len(norm.mean) for a, norm in zip(arrays, normalizers)):
        raise ValueError("The reader blocks differ from the fitted configuration")
    matrix = np.concatenate([norm.transform(a) for norm, a in zip(normalizers, arrays)], axis=1)
    return matrix / np.float32(np.sqrt(len(arrays)))


def _rbf(left, right, gamma):
    """RBF Gram matrix. Compute distances in double precision on the allocated device."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.inference_mode():
        a = torch.as_tensor(left, device=device, dtype=torch.float64)
        b = a if right is left else torch.as_tensor(right, device=device, dtype=torch.float64)
        distances = a.square().sum(1)[:, None] + b.square().sum(1)[None, :] - 2 * (a @ b.T)
        return distances.clamp_min_(0).mul_(-gamma).exp_().cpu().numpy()


@dataclass
class KernelHead:
    normalizers: tuple
    estimator: SVC
    gamma: float
    support_features: np.ndarray
    fit_indices: np.ndarray
    support_indices: np.ndarray
    row_weights: np.ndarray

    def predict_scores(self, blocks):
        x = _join(_blocks(blocks), self.normalizers)
        margins = []
        for start in range(0, len(x), 512):
            query = x[start:start + 512]
            # libsvm indexes a precomputed matrix by original training row.
            # Every column outside the learned support set has coefficient zero.
            kernel = np.zeros((len(query), len(self.fit_indices)), dtype=np.float64)
            kernel[:, self.estimator.support_] = _rbf(query, self.support_features, self.gamma)
            margins.append(self.estimator.decision_function(kernel))
        scores = np.concatenate(margins)
        return expit(scores) if scores.ndim == 1 else softmax(scores, axis=1)


def fit_svm(blocks, labels, groups, row_indices):
    arrays = _blocks(blocks)
    labels, groups, row_indices = map(np.asarray, (labels, groups, row_indices))
    if any(x.shape != (len(arrays[0]),) for x in (labels, groups, row_indices)):
        raise ValueError("Expected one target, specimen and manifest index per fitting field")
    classes = tuple(np.unique(labels))
    if (classes not in ((0, 1), (1, 2, 3, 4)) or labels.dtype.kind not in "iu"
            or row_indices.dtype.kind not in "iu" or len(np.unique(row_indices)) != len(row_indices)):
        raise ValueError("Invalid fitting targets or row provenance")
    normalizers = tuple(NativeSpace.fit(a) for a in arrays)
    x = _join(arrays, normalizers)
    variance = x.var(dtype=np.float64)
    if variance <= 0:
        raise ValueError("A fixed-kernel fit requires nonconstant training descriptors")
    gamma = float(1.0 / (x.shape[1] * variance))
    gram = _rbf(x, x, gamma)
    np.fill_diagonal(gram, 1.0)
    weights = class_stem_weights(labels, groups)
    estimator = SVC(kernel="precomputed", C=10., tol=.001, probability=False,
                    decision_function_shape="ovr", break_ties=True, cache_size=384)
    estimator.fit(gram, labels, sample_weight=weights)
    if estimator.fit_status_ != 0 or not np.array_equal(estimator.classes_, classes):
        raise RuntimeError("SVM convergence or class-order check failed")
    support = estimator.support_
    return KernelHead(normalizers, estimator, gamma, x[support], row_indices.copy(),
                      row_indices[support].copy(), weights)
