"""Torch form of magset/image_hybrid.py NativeHeads (linear variant) and the H1 late fusion."""
import torch
from torch import nn
from torch.nn import functional as F

UNI_WIDTH, CONCH_WIDTH = 1536, 512
# dual_predictions()["hybrid_linear"] in magset/image_hybrid.py
GATE_FUSION = (0.80, 0.20)
SUBTYPE_FUSION = (0.65, 0.35)
PROBABILITY_FLOOR = 1e-7


class ProbeHeads(nn.Module):
    """Standardize, L2-normalize rows, then a binary gate and a four-way subtype logistic layer."""

    def __init__(self, width: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.gate = nn.Linear(width, 1)
        self.subtype = nn.Linear(width, 4)

    def forward(self, features):
        x = (features - self.mean) / self.scale
        x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-9)
        return self.gate(x)[:, 0], self.subtype(x)


def binary_logits(malignant_logit):
    return torch.stack([torch.zeros_like(malignant_logit), malignant_logit], dim=1)


def single_logits(heads: ProbeHeads, features):
    gate, subtype = heads(features)
    return binary_logits(gate), subtype


def fused_logits(uni_heads: ProbeHeads, conch_heads: ProbeHeads, uni_features, conch_features):
    """Average probabilities as NativeHybrid does, then return logits whose softmax gives those probabilities."""
    u_gate, u_sub = uni_heads(uni_features)
    c_gate, c_sub = conch_heads(conch_features)
    p_gate = GATE_FUSION[0] * torch.sigmoid(u_gate) + GATE_FUSION[1] * torch.sigmoid(c_gate)
    p_sub = SUBTYPE_FUSION[0] * F.softmax(u_sub, dim=1) + SUBTYPE_FUSION[1] * F.softmax(c_sub, dim=1)
    p_gate = p_gate.clamp(PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    return binary_logits(torch.log(p_gate) - torch.log1p(-p_gate)), torch.log(p_sub.clamp_min(PROBABILITY_FLOOR))
