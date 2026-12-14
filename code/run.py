"""Few-shot experiments: readout x k x seed on one dataset.

usage: python run.py <DS> <exp> [--dev]
  exp = main      : readouts {mean,sum,max,attn,nor}, line graph, k-grid + full
        ablate    : topology {line, chain, none(=no message passing)} for mean and nor
        select    : support selection {kmeans (class-wise), random, coldstart} for mean and nor
  --dev : design-time protocol; evaluates on a held-out 30% of the TRAINING pool (never the test set)
Strict few-shot protocol: no labelled validation set, fixed number of epochs.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, roc_auc_score

from common import ROOT, Batch, feature_stats, load, pooled
from models import READOUTS, LineGraphNet

KS = (2, 4, 6, 10, 20, 25, 50)
SEEDS = (0, 1, 2, 3, 4)
EPOCHS_FS, EPOCHS_FULL, LR, WD = 100, 30, 1e-3, 5e-4


def select_support(pool, P, k, seed, how):
    y = np.array([r["y"] for r in pool])
    rng = np.random.default_rng(seed)
    if how == "random":
        return np.concatenate([rng.choice(np.where(y == c)[0], k, replace=False) for c in (0, 1)])
    if how == "kmeans":  # class-wise diverse-representative selection (protocol of the base paper)
        idx = []
        for c in (0, 1):
            ids = np.where(y == c)[0]
            km = KMeans(k, n_init=4, random_state=seed).fit(P[ids])
            d = ((P[ids][:, None] - km.cluster_centers_[None]) ** 2).sum(-1)
            idx += list(ids[np.unique(d.argmin(0))])
        return np.array(idx)
    if how == "coldstart":  # label-free: cluster the unlabelled pool into 2k groups, label the medoids
        sub = rng.choice(len(pool), min(len(pool), 2000), replace=False)
        km = KMeans(2 * k, n_init=4, random_state=seed).fit(P[sub])
        d = ((P[sub][:, None] - km.cluster_centers_[None]) ** 2).sum(-1)
        return sub[np.unique(d.argmin(0))]
    raise ValueError(how)


def train(recs, mu, sd, readout, seed, kind="line", mp=True, epochs=EPOCHS_FS, bs=None):
    torch.manual_seed(seed)
    mbar = float(np.mean([len(r["x"]) for r in recs]))
    net = LineGraphNet(readout=readout, mp=mp, mbar=mbar)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    rng = np.random.default_rng(seed)
    full = Batch(recs, mu, sd, kind) if bs is None else None
    for _ in range(epochs):
        net.train()
        if bs is None:
            batches = [full]
        else:
            perm = rng.permutation(len(recs))
            batches = [Batch([recs[i] for i in perm[j:j + bs]], mu, sd, kind) for j in range(0, len(perm), bs)]
        for b in batches:
            if b.n < 2:
                continue
            logit, _ = net(b)
            loss = F.binary_cross_entropy_with_logits(logit, b.y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, recs, mu, sd, kind="line"):
    order = np.argsort([len(r["x"]) for r in recs])
    logit = np.zeros(len(recs), np.float32)
    pis = [None] * len(recs)
    for j in range(0, len(order), 256):
        ids = order[j:j + 256]
        b = Batch([recs[i] for i in ids], mu, sd, kind)
        lg, pi = net(b)
        logit[ids] = lg.numpy()
        if pi is not None:
            for i, p in zip(ids, pi.numpy()):
                pis[i] = p[:len(recs[i]["x"])].astype(np.float16)
    return logit, pis


def metrics(logit, y):
    pred = (logit > 0).astype(int)
    return {"f1": float(f1_score(y, pred, average="macro")), "acc": float((pred == y).mean()),
            "auc": float(roc_auc_score(y, logit)) if 0 < y.mean() < 1 else float("nan")}


def main():
    ds, exp = sys.argv[1], sys.argv[2]
    dev = "--dev" in sys.argv
    torch.set_num_threads(4)
    data = load(ds)
    pool, test = data["train"], data["test"]
    if dev:  # carve a development evaluation set out of the training pool
        perm = np.random.default_rng(123).permutation(len(pool))
        cut = int(0.7 * len(pool))
        pool, test = [data["train"][i] for i in perm[:cut]], [data["train"][i] for i in perm[cut:]]
    mu, sd = feature_stats(pool)  # label-free statistics of the unlabelled pool
    P = pooled(pool, mu, sd)
    yte = np.array([r["y"] for r in test])
    tag = f"{exp}{'_dev' if dev else ''}"
    out = open(f"{ROOT}/results/{tag}_{ds}.jsonl", "a")
    os.makedirs(f"{ROOT}/results/scores", exist_ok=True)

    if exp == "main":
        cfgs = [dict(readout=r, kind="line", mp=True, sel="kmeans") for r in READOUTS]
    elif exp == "ablate":
        cfgs = [dict(readout=r, kind=kd, mp=mp, sel="kmeans") for r in ("mean", "nor")
                for kd, mp in (("chain", True), ("none", False))]
    elif exp == "select":
        cfgs = [dict(readout=r, kind="line", mp=True, sel=s) for r in ("mean", "nor") for s in ("random", "coldstart")]
    ks = list(KS) + (["full"] if exp == "main" else [])
    if dev:
        ks = [4, 10, 25, 50]

    for k in ks:
        for cfg in cfgs:
            name = f"{cfg['readout']}|{cfg['kind']}|{cfg['sel']}"
            logits, pis_all = [], []
            for s in SEEDS:
                t0 = time.time()
                if k == "full":
                    sup, ep, bs = pool, EPOCHS_FULL, 64
                else:
                    sup = [pool[i] for i in select_support(pool, P, k, s, cfg["sel"])]
                    ep, bs = EPOCHS_FS, None
                if len({r["y"] for r in sup}) < 2:  # cold start can return a single class
                    row = {"ds": ds, "k": k, "seed": s, "method": name, "f1": float("nan"), "acc": float("nan"),
                           "auc": float("nan"), "n_sup": len(sup), "degenerate": True}
                    out.write(json.dumps(row) + "\n"); out.flush()
                    continue
                net = train(sup, mu, sd, cfg["readout"], s, cfg["kind"], cfg["mp"], ep, bs)
                lg, pis = predict(net, test, mu, sd, cfg["kind"])
                logits.append(lg); pis_all.append(pis)
                row = {"ds": ds, "k": k, "seed": s, "method": name, **metrics(lg, yte), "n_sup": len(sup),
                       "pos_frac": float(np.mean([r["y"] for r in sup])), "sec": time.time() - t0}
                out.write(json.dumps(row) + "\n"); out.flush()
            if logits:
                # five-seed ensemble: average of the predicted probabilities
                pe = np.mean([1 / (1 + np.exp(-l)) for l in logits], 0)
                le = np.log(np.clip(pe, 1e-7, 1 - 1e-7) / np.clip(1 - pe, 1e-7, 1 - 1e-7))
                out.write(json.dumps({"ds": ds, "k": k, "seed": "ens", "method": name, **metrics(le, yte)}) + "\n")
                out.flush()
                if not dev:
                    np.save(f"{ROOT}/results/scores/{tag}_{ds}_{k}_{name.replace('|', '-')}.npy", np.stack(logits))
                    if pis_all[0][0] is not None and k in (25, "full"):
                        torch.save(pis_all, f"{ROOT}/results/scores/{tag}_{ds}_{k}_{name.replace('|', '-')}_pi.pt")
            print(ds, k, name, "done", flush=True)


if __name__ == "__main__":
    main()
