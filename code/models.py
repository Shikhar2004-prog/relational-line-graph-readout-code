"""Dense GCN encoder with interchangeable readouts.

All models output `logit` such that sigmoid(logit) = P(word is INCORRECT), and (where
defined) per-node mismatch probabilities `pi` used for error localisation.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

READOUTS = ("mean", "sum", "max", "attn", "nor")


class MaskedBN(nn.Module):
    """Batch normalisation over the valid nodes of a padded batch."""

    def __init__(self, d, momentum=0.1, eps=1e-5):
        super().__init__()
        self.g, self.b = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d))
        self.register_buffer("rm", torch.zeros(d))
        self.register_buffer("rv", torch.ones(d))
        self.mom, self.eps = momentum, eps

    def forward(self, h, mask):
        if self.training:
            w = mask.unsqueeze(-1)
            cnt = w.sum().clamp(min=1)
            mu = (h * w).sum((0, 1)) / cnt
            var = (((h - mu) ** 2) * w).sum((0, 1)) / cnt
            with torch.no_grad():
                self.rm.lerp_(mu, self.mom)
                self.rv.lerp_(var, self.mom)
        else:
            mu, var = self.rm, self.rv
        return (h - mu) / torch.sqrt(var + self.eps) * self.g + self.b


class LineGraphNet(nn.Module):
    def __init__(self, d_in=70, d=128, layers=3, readout="nor", dropout=0.5, mp=True, mbar=8.0):
        super().__init__()
        self.readout, self.mp, self.dropout = readout, mp, dropout
        dims = [d_in] + [d] * layers
        self.lin = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.bn = nn.ModuleList(MaskedBN(d) for _ in range(layers))
        self.head = nn.Linear(d, 1)
        if readout == "attn":  # attention-based MIL pooling (Ilse et al., 2018)
            self.att = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
        if readout == "nor":
            # start from P(correct) = 1/2 for a word of typical size mbar
            p0 = 1 - 0.5 ** (1.0 / mbar)
            nn.init.constant_(self.head.bias, math.log(p0 / (1 - p0)))

    def encode(self, b):
        h = b.X
        L = len(self.lin)
        for i, (lin, bn) in enumerate(zip(self.lin, self.bn)):
            h = lin(h)
            if self.mp:
                h = torch.bmm(b.S, h)
            h = F.relu(bn(h, b.mask))
            if i < L - 1:
                h = F.dropout(h, self.dropout, self.training)
            h = h * b.mask.unsqueeze(-1)
        return h

    def forward(self, b):
        h, mask = self.encode(b), b.mask
        m = mask.sum(1, keepdim=True).clamp(min=1)
        pi = None
        if self.readout == "mean":
            logit = self.head((h.sum(1)) / m).squeeze(-1)
        elif self.readout == "sum":
            logit = self.head(h.sum(1)).squeeze(-1)
        elif self.readout == "max":
            logit = self.head(h.masked_fill(mask.unsqueeze(-1) == 0, -1e9).max(1).values).squeeze(-1)
        elif self.readout == "attn":
            a = self.att(h).squeeze(-1).masked_fill(mask == 0, -1e9).softmax(1)
            logit = self.head((h * a.unsqueeze(-1)).sum(1)).squeeze(-1)
            pi = a
        elif self.readout == "nor":
            g = self.head(h).squeeze(-1)
            pi = torch.sigmoid(g) * mask
            nll_c = (F.softplus(g) * mask).sum(1)  # -log P(correct) = sum_v softplus(g_v)
            # logit of INCORRECT = log(1 - e^{-t}) + t, computed stably
            t = nll_c.clamp(min=1e-6)
            logit = torch.log(-torch.expm1(-t)) + t
        else:
            raise ValueError(self.readout)
        return logit, pi
