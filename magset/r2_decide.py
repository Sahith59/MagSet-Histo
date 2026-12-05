"""R2 decision rules over saved dual-step probabilities: blends and the CONCH text prior on the subtype step."""
import numpy as np
from scipy.special import log_softmax, softmax


def zero_shot_subtype(sims, scale):
    """sims: (versions, n, 8) cosine similarities to A F PT TA DC LC MC PC prototypes. Mean over versions of P(subtype)."""
    return softmax(scale * np.asarray(sims)[..., 4:], axis=-1).mean(0)


def fuse_prior(ps, prior, weight):
    """Product of experts on the subtype step: log ps + weight * log prior, renormalized."""
    if weight == 0:
        return ps
    return softmax(np.log(np.clip(ps, 1e-12, 1)) + weight * np.log(np.clip(prior, 1e-12, 1)), axis=1)


def blend(parts, weights=None):
    """parts: list of (pm, ps). Arithmetic mean of probabilities."""
    w = np.full(len(parts), 1 / len(parts)) if weights is None else np.asarray(weights, float) / np.sum(weights)
    return sum(wi * p[0] for wi, p in zip(w, parts)), sum(wi * p[1] for wi, p in zip(w, parts))


def log_probs(ps):
    return log_softmax(np.log(np.clip(ps, 1e-12, 1)), axis=1)
