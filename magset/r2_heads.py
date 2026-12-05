"""R2 dual-step heads over frozen UNI2-h / CONCH readouts: vectors, token grids and tile sets."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from magset.attention_heads import TokenBranch


class TileAttention(nn.Module):
    """Gated attention-MIL pooling over the tiles of one photo (Ilse et al. 2018)."""

    def __init__(self, width, channels, hidden=128):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))
        self.v, self.u = nn.Linear(channels, hidden), nn.Linear(channels, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, tiles):
        h = self.project(tiles)
        score = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h)))
        return (h * torch.softmax(score, dim=1)).sum(1)


def branch(kind, width, channels, technique):
    if kind == "vec":
        return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))
    if kind == "grid":
        return TokenBranch(width, channels, technique)
    if kind == "set":
        return TileAttention(width, channels)
    if kind == "setmean":
        return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels), Mean(1))
    raise ValueError(kind)


class Mean(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return x.mean(self.dim)


class R2Head(nn.Module):
    """inputs: list of (name, kind, width). Returns gate logits [B,2] and subtype logits [B,4]."""

    def __init__(self, inputs, technique="globalctx", channels=256, dropout=.4, linear=False):
        super().__init__()
        self.names = [n for n, _, _ in inputs]
        self.branches = nn.ModuleList(branch(k, w, channels, technique) for _, k, w in inputs)
        self.linear = linear
        self.drop = nn.Dropout(dropout)
        width = channels * len(inputs)
        self.gate, self.subtype = nn.Linear(width, 2), nn.Linear(width, 4)

    def embed(self, batch):
        x = torch.cat([b(batch[n]) for n, b in zip(self.names, self.branches)], 1)
        return self.drop(x if self.linear else F.gelu(x))

    def forward(self, batch):
        x = self.embed(batch)
        return self.gate(x), self.subtype(x)


def balanced_weights(labels, groups, mode):
    """sqrt: 1/sqrt(class photos * patient photos) as in the baseline. patient: every class and every patient in it equal."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    if mode == "sqrt":
        _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
        w = 1 / np.sqrt(np.bincount(labels)[labels] * counts[index])
    elif mode == "patient":
        w = np.empty(len(labels))
        classes = np.unique(labels)
        for c in classes:
            m = labels == c
            _, index, counts = np.unique(groups[m], return_inverse=True, return_counts=True)
            w[m] = 1 / (len(counts) * counts[index])
    elif mode == "none":
        w = np.ones(len(labels))
    else:
        raise ValueError(mode)
    return w / w.mean()


def decide(pm, ps, threshold=.5, bias=None):
    logits = np.log(np.clip(ps, 1e-12, 1)) + (0 if bias is None else np.asarray(bias))
    return np.where(pm >= threshold, logits.argmax(1) + 1, 0)
