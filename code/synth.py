"""Synthetic validation of the theory (Sections 3-4 of the paper).
 A: exact scalar model, AUC vs word length for mean / max / Bayes (noisy-OR) statistics
 B: phase diagram AUC(Bayes) - AUC(mean) over (delta, n)
 C: trained GCNs (mean vs noisy-OR readout) on synthetic 70-d relational line graphs
Outputs results/synth_*.json"""
import json, os, sys
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from graphs import gcn_norm, line_graph_adj

ROOT = os.environ.get("RLG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rng = np.random.default_rng(0)


def stats_scalar(n, s, delta, T=20000, K=0):
    """Returns AUCs of (mean, propagated mean, max, bayes) for s shifted a-nodes among n."""
    m = 2 * n - 1
    X0 = rng.standard_normal((T, m)); X1 = rng.standard_normal((T, m))
    for t in range(T):  # anomalies only on a-nodes (even indices)
        X1[t, 2 * rng.choice(n, s, replace=False)] += delta
    y = np.r_[np.zeros(T), np.ones(T)]; X = np.r_[X0, X1]
    c = np.linalg.matrix_power(gcn_norm(line_graph_adj(n)), 3) @ np.ones(m) / m
    eps = s / n
    a = X[:, 0::2]
    bayes = np.log1p(eps * np.expm1(np.clip(delta * a - delta ** 2 / 2, -50, 50))).sum(1)
    return {"mean": roc_auc_score(y, a.mean(1)), "mean_all": roc_auc_score(y, X.mean(1)),
            "gcn_mean": roc_auc_score(y, X @ c), "max": roc_auc_score(y, a.max(1)), "bayes": roc_auc_score(y, bayes)}


def A():
    out = []
    for delta in (1.0, 2.0, 3.0, 4.0):
        for n in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
            r = stats_scalar(n, 1, delta)
            m = 2 * n - 1
            r.update(n=n, delta=delta, th_mean=float(norm.cdf(delta / np.sqrt(2 * n))),
                     th_mean_all=float(norm.cdf(delta / np.sqrt(2 * m))),
                     th_bound=float(norm.cdf(2.5 * delta / np.sqrt(2 * m))))
            out.append(r); print(r, flush=True)
    json.dump(out, open(f"{ROOT}/results/synth_A.json", "w"))


def B():
    out = []
    for delta in np.arange(0.25, 5.01, 0.25):
        for n in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
            r = stats_scalar(n, 1, float(delta), T=6000)
            out.append({"n": n, "delta": float(delta), "mean": r["mean_all"], "bayes": r["bayes"], "max": r["max"]})
        print(delta, flush=True)
    json.dump(out, open(f"{ROOT}/results/synth_B.json", "w"))


def C():
    import torch
    from run import train, predict, metrics
    torch.set_num_threads(8)
    out = []
    d = 70
    u = rng.standard_normal(d); u /= np.linalg.norm(u)

    def make(N, n, delta, r):
        recs = []
        for i in range(N):
            x = r.standard_normal((2 * n - 1, d)).astype(np.float32)
            y = i % 2
            if y:
                x[2 * r.integers(n)] += delta * u
            recs.append({"x": x, "n": n, "y": y})
        return recs
    for delta in (2.0, 4.0, 6.0):
        for n in (2, 4, 8, 16, 32):
            test = make(2000, n, delta, np.random.default_rng(1))
            for k in (25, 200):
                for ro in ("mean", "sum", "max", "attn", "nor"):
                    for s in range(5):
                        sup = make(2 * k, n, delta, np.random.default_rng(100 + s))
                        net = train(sup, np.zeros(d, np.float32), np.ones(d, np.float32), ro, s)
                        lg, _ = predict(net, test, np.zeros(d, np.float32), np.ones(d, np.float32))
                        out.append({"delta": delta, "n": n, "k": k, "readout": ro, "seed": s,
                                    **metrics(lg, np.array([t["y"] for t in test]))})
                print(delta, n, k, flush=True)
            json.dump(out, open(f"{ROOT}/results/synth_C.json", "w"))


if __name__ == "__main__":
    {"A": A, "B": B, "C": C}[sys.argv[1]]()
