"""Token-grid attention techniques and dual-step heads for one frozen-encoder photo."""
import torch
from torch import nn
from torch.nn import functional as F

TECHNIQUES = ("none", "nonlocal", "spatialseq", "globalctx")


class NonLocal(nn.Module):
    def __init__(self, channels):
        super().__init__()
        inner = channels // 2
        self.theta, self.phi, self.g = (nn.Conv2d(channels, inner, 1, bias=False) for _ in range(3))
        self.out = nn.Conv2d(inner, channels, 1, bias=False)

    def forward(self, x):
        b, _, h, w = x.shape
        theta, phi, g = (f(x).flatten(2).transpose(1, 2) for f in (self.theta, self.phi, self.g))
        mixed = torch.softmax(theta @ phi.transpose(1, 2), dim=-1) @ g
        return x + self.out(mixed.transpose(1, 2).reshape(b, -1, h, w))


class SpatialSequence(nn.Module):
    """One ConvLSTM step from a zero state, used as a multiplicative gate."""

    def __init__(self, channels):
        super().__init__()
        self.input_gate, self.candidate, self.output_gate = (
            nn.Conv2d(channels, channels, 3, padding=1) for _ in range(3))

    def forward(self, x):
        cell = F.hardsigmoid(self.input_gate(x)) * torch.tanh(self.candidate(x))
        return x + x * F.hardsigmoid(self.output_gate(x)) * torch.tanh(cell)


class GlobalContext(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.score = nn.Conv2d(channels, 1, 1, bias=False)
        self.down = nn.Conv2d(channels, channels // reduction, 1, bias=False)
        self.up = nn.Conv2d(channels // reduction, channels, 1, bias=False)
        for layer in (self.score, self.down, self.up):
            nn.init.kaiming_normal_(layer.weight)

    def forward(self, x):
        weight = torch.softmax(self.score(x).flatten(2), dim=-1)
        context = (x.flatten(2) * weight).sum(-1)[:, :, None, None]
        return x + self.up(F.relu(self.down(context)))


def technique(name, channels):
    return {"none": nn.Identity, "nonlocal": lambda: NonLocal(channels),
            "spatialseq": lambda: SpatialSequence(channels),
            "globalctx": lambda: GlobalContext(channels)}[name]()


class TokenBranch(nn.Module):
    def __init__(self, width, channels, name):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))
        self.block = technique(name, channels)

    def forward(self, tokens):
        return self.block(self.project(tokens).permute(0, 3, 1, 2)).mean((2, 3))


class DualStep(nn.Module):
    """kind is uni, concat or sslvl. Returns binary logits, subtype logits and a penalty."""

    def __init__(self, kind, name, prototypes=None, scale=None, channels=256, dropout=.4):
        super().__init__()
        self.kind = kind
        self.uni_vec = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, channels))
        self.uni_tok = TokenBranch(1536, channels, name)
        width = 2 * channels
        if kind != "uni":
            self.conch_vec = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, channels))
            self.conch_tok = TokenBranch(768, channels, name)
            width *= 2
        self.drop = nn.Dropout(dropout)
        if kind == "sslvl":
            self.to_text = nn.Linear(width, 512, bias=False)
            self.prototypes = nn.Parameter(prototypes.clone())
            self.bias = nn.Parameter(torch.zeros(len(prototypes)))
            self.register_buffer("anchor", prototypes.clone())
            self.scale = scale
        else:
            self.gate, self.subtype = nn.Linear(width, 2), nn.Linear(width, 4)

    def forward(self, batch):
        parts = [self.uni_vec(batch["uni_vec"]), self.uni_tok(batch["uni_tok"])]
        if self.kind != "uni":
            parts += [self.conch_vec(batch["conch_vec"]), self.conch_tok(batch["conch_tok"])]
        x = self.drop(F.gelu(torch.cat(parts, 1)))
        if self.kind != "sslvl":
            return self.gate(x), self.subtype(x), x.new_zeros(())
        z, text = F.normalize(self.to_text(x), dim=-1), batch["conch_text"]
        fused = F.normalize(.5 * text + .5 * z, dim=-1)
        s = self.scale * fused @ F.normalize(self.prototypes, dim=-1).T + self.bias
        gate = torch.stack([torch.logsumexp(s[:, :4], 1), torch.logsumexp(s[:, 4:], 1)], 1)
        penalty = (self.prototypes - self.anchor).square().sum() + (z - text).square().sum(1).mean()
        return gate, s[:, 4:], penalty
