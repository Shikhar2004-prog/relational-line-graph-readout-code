"""Data loading for the relational-line-graph benchmarks (70-d node features).

Each word is a graph with m = 2n - 1 nodes ordered a_0, b_0, a_1, ..., a_{n-1}
(a_i: real-vs-synthetic comparison of character i, b_i: transition R_i -> R_{i+1}).
Label y = 1 means INCORRECT (claim differs from ground truth), i.e. "an error is present".
"""
import os

import numpy as np
import torch

from graphs import gcn_norm, line_graph_adj

ROOT = os.environ.get("RLG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASETS = {"FUNSD": "tess", "CORD": "tess", "IIIT5K": "tess", "SROIE": "tess", "IAM": "trocr",
            "PRINT-sans": "tess", "PRINT-serif": "tess", "PRINT-mono": "tess"}
DEV_SETS = ("FUNSD", "CORD")  # used for all design decisions; the others are held out
CASE = {"IIIT5K": "alnum", "SROIE": "case"}


def norm_text(s, ds):
    s = " ".join(s.split())
    ci = CASE.get(ds)
    if ci == "case":
        return s.lower()
    if ci == "alnum":
        return "".join(c for c in s.lower() if c.isalnum())
    return s


def edit_distance(a, b):
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
    return dp[-1]


def load(ds):
    """Returns dict(train=[...], test=[...]) of word records with fields
    x (m,70), n, y (1 = incorrect), ed, sub (substitution-only error), claim, gt."""
    raw = torch.load(f"{ROOT}/data/linegraph_{ds}_{DATASETS[ds]}.pt", weights_only=False)
    out = {"train": [], "test": []}
    for w in raw:
        c, g = norm_text(w["claim"], ds), norm_text(w["gt"], ds)
        x = np.nan_to_num(np.asarray(w["x"], dtype=np.float32), posinf=0.0, neginf=0.0)
        n = (len(x) + 1) // 2
        rec = {"id": w["id"], "x": x, "n": n, "y": int(c != g), "ed": edit_distance(c, g),
               "claim": w["claim"], "gt": w["gt"], "nclaim": c, "ngt": g}
        # substitution-only errors keep character alignment: the mismatch is local
        rec["sub"] = bool(rec["y"] and len(c) == len(g))
        out[w["split"]].append(rec)
    return out


class Batch:
    """Dense padded batch: X (B,M,70), S (B,M,M) normalised adjacency, mask (B,M), y (B)."""

    def __init__(self, recs, mu, sd, kind="line", device="cpu"):
        B, M = len(recs), max(len(r["x"]) for r in recs)
        X = np.zeros((B, M, recs[0]["x"].shape[1]), np.float32)
        S = np.zeros((B, M, M), np.float32)
        mask = np.zeros((B, M), np.float32)
        rs = np.zeros((B, M), np.float32)
        cache = {}
        for i, r in enumerate(recs):
            m = len(r["x"])
            X[i, :m] = np.clip((r["x"] - mu) / sd, -6, 6)
            if m not in cache:
                cache[m] = gcn_norm(line_graph_adj(r["n"], kind)).astype(np.float32)
            S[i, :m, :m] = cache[m]
            mask[i, :m] = 1
            rs[i, 0:m:2] = 1
        t = lambda a: torch.from_numpy(a).to(device)
        self.X, self.S, self.mask, self.rs = t(X), t(S), t(mask), t(rs)
        self.y = torch.tensor([r["y"] for r in recs], dtype=torch.float32, device=device)
        self.n = len(recs)


def feature_stats(recs):
    allx = np.concatenate([r["x"] for r in recs])
    return allx.mean(0), allx.std(0) + 1e-6


def pooled(recs, mu, sd):
    """Mean-pooled standardised node features (used for k-means support selection)."""
    return np.stack([np.clip((r["x"] - mu) / sd, -6, 6).mean(0) for r in recs])
