"""Turns results/ into paper/numbers.tex, paper/tables/*.tex and paper/figs/*.pdf.
Every number in the paper is produced here."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from common import DATASETS, ROOT, feature_stats, load, norm_text
from graphs import gcn_norm, line_graph_adj, line_graph_spectrum

P = f"{ROOT}/paper"
os.makedirs(f"{P}/tables", exist_ok=True)
os.makedirs(f"{P}/figs", exist_ok=True)
ORDER = ["FUNSD", "CORD", "SROIE", "IIIT5K", "IAM", "PRINT-sans", "PRINT-serif", "PRINT-mono"]
DS = [d for d in ORDER if os.path.exists(f"{ROOT}/data/linegraph_{d}_{DATASETS[d]}.pt")
      and os.path.exists(f"{ROOT}/results/main_{d}.jsonl")
      and any('"k": "full", "seed": "ens", "method": "nor' in l for l in open(f"{ROOT}/results/main_{d}.jsonl"))]
RO = ["mean", "sum", "max", "attn", "nor"]
RON = {"mean": "Mean", "sum": "Sum", "max": "Max", "attn": "Attention", "nor": "SER (ours)"}
COL = {"mean": "#2a78d6", "sum": "#eb6834", "max": "#1baf7a", "attn": "#eda100", "nor": "#6250d6"}
MK = {"mean": "o", "sum": "s", "max": "^", "attn": "D", "nor": "*"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.8,
                     "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
NUM = {}


def tex(name, val):
    NUM[name] = val


def dsname(d):
    return d.replace("PRINT-", "PRINT-LR/")


def sub_positions(r, ds):
    """Indices of substituted characters when claim and truth are aligned, else None."""
    c, g = r["claim"], r["gt"]
    if len(c) != len(g) or r["n"] != len(c):
        return None
    return [i for i, (a, b) in enumerate(zip(c, g)) if norm_text(a, ds) != norm_text(b, ds)]


# ------------------------------------------------------------------ datasets + regime diagnostic
def datasets_and_regime():
    rows, pts = [], {}
    for ds in DS:
        d = load(ds)
        tr, te = d["train"], d["test"]
        al = tr + te
        inc = [r for r in al if r["y"]]
        n = np.array([r["n"] for r in al])
        single = np.mean([r["ed"] == 1 for r in inc])
        mu, sd = feature_stats(tr)
        neg = np.concatenate([np.clip((r["x"] - mu) / sd, -6, 6)[0::2] for r in tr if r["y"] == 0])
        pos = []
        for r in tr:
            if r["y"]:
                sp = sub_positions(r, ds)
                if sp:
                    x = np.clip((r["x"] - mu) / sd, -6, 6)[0::2]
                    pos += [x[i] for i in sp]
        pos = np.array(pos)
        rng = np.random.default_rng(0)
        if len(neg) > 6000:
            neg = neg[rng.choice(len(neg), 6000, replace=False)]
        Xn, yn = np.r_[neg, pos], np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        pr = cross_val_predict(LogisticRegression(max_iter=4000, C=0.1), Xn, yn, cv=5, method="predict_proba")[:, 1]
        auc = roc_auc_score(yn, pr)
        delta = float(np.sqrt(2) * norm.ppf(auc))
        nbar = float(n.mean())
        bd = float(np.sqrt(2 * np.log(nbar)))
        pts[ds] = (nbar, delta)
        rows.append([dsname(ds), len(tr), len(te), 100 * np.mean([r["y"] for r in te]), nbar, 100 * single,
                     len(pos), auc, delta, bd, "sparse" if delta > bd else "dilution"])
    with open(f"{P}/tables/datasets.tex", "w") as f:
        for r in rows:
            f.write("{} & {} & {} & {:.1f} & {:.1f} & {:.1f} & {} & {:.3f} & {:.2f} & {:.2f} & {} \\\\\n".format(*r))
    doc = [r[5] for r in rows if r[0] in ("FUNSD", "CORD", "SROIE")]
    tex("numSingleMin", f"{min(doc):.0f}"); tex("numSingleMax", f"{max(doc):.0f}")
    tex("numDeltaMin", f"{min(r[8] for r in rows):.2f}"); tex("numDeltaMax", f"{max(r[8] for r in rows):.2f}")
    tex("numNodeAucMin", f"{min(r[7] for r in rows):.2f}"); tex("numNodeAucMax", f"{max(r[7] for r in rows):.2f}")
    tex("numSparse", str(sum(r[10] == "sparse" for r in rows))); tex("numDatasets", str(len(rows)))
    # node evidence by word length, pooled over datasets
    for nm, lo, hi in (("Short", 2, 4), ("Long", 7, 99)):
        aucs = []
        for ds in DS:
            tr = load(ds)["train"]
            mu, sd = feature_stats(tr)
            sel = [r for r in tr if lo <= r["n"] <= hi]
            neg = [np.clip((r["x"] - mu) / sd, -6, 6)[0::2] for r in sel if r["y"] == 0]
            pos = [np.clip((r["x"] - mu) / sd, -6, 6)[0::2][i] for r in sel if r["y"] for i in (sub_positions(r, ds) or [])]
            if len(pos) >= 30 and len(neg) >= 30:
                neg = np.concatenate(neg)[:6000]
                Xn, yn = np.r_[neg, np.array(pos)], np.r_[np.zeros(len(neg)), np.ones(len(pos))]
                pr = cross_val_predict(LogisticRegression(max_iter=4000, C=0.1), Xn, yn, cv=5, method="predict_proba")[:, 1]
                aucs.append(roc_auc_score(yn, pr))
        tex("nodeAuc" + nm, f"{np.mean(aucs):.3f}" if aucs else "n/a"); tex("nodeAucN" + nm, str(len(aucs)))
    json.dump(pts, open(f"{ROOT}/results/regime.json", "w"))
    return pts


# ------------------------------------------------------------------ main results
def read(exp):
    fs = [f"{ROOT}/results/{exp}_{d}.jsonl" for d in DS if os.path.exists(f"{ROOT}/results/{exp}_{d}.jsonl")]
    df = pd.concat([pd.read_json(f, lines=True, dtype={"k": str, "seed": str}) for f in fs])
    df["readout"] = df.method.str.split("|").str[0]
    df["kind"] = df.method.str.split("|").str[1]
    df["sel"] = df.method.str.split("|").str[2]
    return df


def main_tables():
    df = read("main")
    s = df[df.seed != "ens"]
    for k, nm in (("25", "k25"), ("full", "full")):
        with open(f"{P}/tables/main_{nm}.tex", "w") as f:
            f.write("\\begin{tabular}{l*{%d}{c}c}\n\\toprule\nReadout & " % len(DS) + " & ".join(dsname(d).replace("PRINT-LR/", "P/") for d in DS) + " & Avg. \\\\\n\\midrule\n")
            for met in ("auc", "f1"):
                f.write("\\multicolumn{%d}{l}{\\textit{%s}}\\\\\n" % (len(DS) + 2, "AUROC" if met == "auc" else "Macro F1"))
                g = s[s.k == k].groupby(["readout", "ds"])[met].agg(["mean", "std"])
                best = {d: max(g.loc[(r, d), "mean"] for r in RO) for d in DS}
                for r in RO:
                    cells = []
                    for d in DS:
                        m_, sd_ = g.loc[(r, d), "mean"], g.loc[(r, d), "std"]
                        c = f"{m_:.3f}"
                        if abs(m_ - best[d]) < 5e-4:
                            c = "\\best{" + c + "}"
                        cells.append(c + "{\\tiny$\\pm$" + f"{sd_:.3f}".lstrip("0") + "}")
                    avg = np.mean([g.loc[(r, d), "mean"] for d in DS])
                    f.write(RON[r] + " & " + " & ".join(cells) + f" & {avg:.3f} \\\\\n")
                if met == "auc":
                    f.write("\\midrule\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
        g = s[s.k == k].groupby(["readout", "ds"])["auc"].mean().unstack()
        nm2 = "fs" if nm == "k25" else "full"
        for r in RO:
            tex(f"avgAuc{nm2}{r}", f"{g.loc[r].mean():.3f}")
        d_ = (g.loc["nor"] - g.loc["mean"])
        tex(f"serWins{nm2}", str(int((d_ > 0).sum())))
        tex(f"serDiffMin{nm2}", f"{d_.min():+.3f}"); tex(f"serDiffMax{nm2}", f"{d_.max():+.3f}")
        tex(f"spread{nm2}", f"{(g.max(0) - g.min(0)).mean():.3f}")
    # learning curves
    ks = ["2", "4", "6", "10", "20", "25", "50"]
    ncol = 4
    nrow = int(np.ceil(len(DS) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.0 * nrow), sharex=True)
    axes = np.atleast_2d(axes)
    for ax, d in zip(axes.ravel(), DS):
        for r in RO:
            m = s[(s.ds == d) & (s.readout == r)].groupby("k")["auc"].mean()
            ax.plot(range(len(ks)), [m[k] for k in ks], color=COL[r], marker=MK[r], ms=4 if r != "nor" else 7,
                    label=RON[r], lw=2.2 if r in ("mean", "nor") else 1.2, alpha=1 if r in ("mean", "nor") else 0.8)
            full = s[(s.ds == d) & (s.readout == r) & (s.k == "full")]["auc"].mean()
            ax.plot([len(ks) + 0.2], [full], color=COL[r], marker=MK[r], ms=4 if r != "nor" else 7, ls="none")
        ax.axvline(len(ks) - 0.4, color=GRID, lw=1)
        ax.set_xticks(list(range(len(ks))) + [len(ks) + 0.2]); ax.set_xticklabels(ks + ["all"], fontsize=7)
        ax.set_title(dsname(d), fontsize=9, color=INK)
    for ax in axes.ravel()[len(DS):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("AUROC")
    for ax in axes[-1]:
        ax.set_xlabel("labels per class $k$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.04), fontsize=8)
    fig.tight_layout(); fig.savefig(f"{P}/figs/curves.pdf"); plt.close(fig)


def ablation_tables():
    df = pd.concat([read("main"), read("ablate")]) if glob.glob(f"{ROOT}/results/ablate_*.jsonl") else None
    if df is not None:
        s = df[(df.seed != "ens") & (df.k == "25") & df.readout.isin(["mean", "nor"])]
        have = [d for d in DS if ((s.ds == d) & (s.kind == "none")).sum() >= 10]
        g = s[s.ds.isin(have)].groupby(["readout", "kind", "ds"])["auc"].mean().unstack()
        with open(f"{P}/tables/ablate.tex", "w") as f:
            f.write("\\begin{tabular}{ll*{%d}{c}c}\n\\toprule\nReadout & Graph & " % len(have) + " & ".join(dsname(d).replace("PRINT-LR/", "P/") for d in have) + " & Avg. \\\\\n\\midrule\n")
            for r in ("mean", "nor"):
                for kd, nm in (("line", "relational line graph $\\Lambda_n$"), ("chain", "Hamiltonian path"), ("none", "no message passing")):
                    f.write(f"{RON[r]} & {nm} & " + " & ".join(f"{g.loc[(r, kd), d]:.3f}" for d in have)
                            + f" & {g.loc[(r, kd)].mean():.3f} \\\\\n")
                if r == "mean":
                    f.write("\\midrule\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
        tex("ablN", str(len(have)))
        gm = g.loc["mean"]
        tex("ablEdgeGap", f"{abs(gm.loc['line'] - gm.loc['chain']).max():.3f}")
        tex("ablMpGap", f"{(gm.loc['line'] - gm.loc['none']).mean():+.3f}")
    if glob.glob(f"{ROOT}/results/select_*.jsonl"):
        df = pd.concat([read("main"), read("select")])
        s = df[(df.seed != "ens") & (df.k == "25") & df.readout.isin(["mean", "nor"])]
        have = [d for d in DS if ((s.ds == d) & (s.sel == "coldstart")).sum() >= 10]
        if have:
            g = s[s.ds.isin(have)].groupby(["readout", "sel", "ds"])["auc"].mean().unstack()
            with open(f"{P}/tables/select.tex", "w") as f:
                f.write("\\begin{tabular}{ll*{%d}{c}c}\n\\toprule\nReadout & Support selection & " % len(have) + " & ".join(dsname(d).replace("PRINT-LR/", "P/") for d in have) + " & Avg. \\\\\n\\midrule\n")
                for r in ("mean", "nor"):
                    for sl, nm in (("kmeans", "class-wise $k$-means \\cite{saxena2026}"), ("random", "random"), ("coldstart", "label-free $k$-means")):
                        f.write(f"{RON[r]} & {nm} & " + " & ".join(f"{g.loc[(r, sl), d]:.3f}" for d in have)
                                + f" & {g.loc[(r, sl)].mean():.3f} \\\\\n")
                    if r == "mean":
                        f.write("\\midrule\n")
                f.write("\\bottomrule\n\\end{tabular}\n")
            g2 = g
            tex("selColdMean", f"{g2.loc[('mean', 'coldstart')].mean():.3f}"); tex("selKmMean", f"{g2.loc[('mean', 'kmeans')].mean():.3f}")
            tex("selRandMean", f"{g2.loc[('mean', 'random')].mean():.3f}")
            tex("selN", str(len(have)))


# ------------------------------------------------------------------ dilution on real data + localisation
def real_dilution(pts):
    bins = [(2, 3), (4, 5), (6, 8), (9, 12), (13, 99)]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
    out = {}
    for ax, (ro, ttl) in zip(axes, (("mean", "Mean readout"), ("nor", "Sparse-evidence readout"))):
        for d, c in zip(DS, plt.cm.tab10(np.linspace(0, 1, 10))):
            f = f"{ROOT}/results/scores/main_{d}_full_{ro}-line-kmeans.npy"
            if not os.path.exists(f):
                continue
            sc = np.load(f).mean(0)
            te = load(d)["test"]
            n = np.array([r["n"] for r in te]); y = np.array([r["y"] for r in te]); e = np.array([r["ed"] for r in te])
            xs, ys = [], []
            for lo, hi in bins:
                msk = (n >= lo) & (n <= hi) & ((y == 0) | (e == 1))
                if (y[msk] == 1).sum() >= 15 and (y[msk] == 0).sum() >= 15:
                    xs.append(np.mean(n[msk])); ys.append(roc_auc_score(y[msk], sc[msk]))
            out[(ro, d)] = (xs, ys)
            ax.plot(xs, ys, marker="o", ms=3.5, lw=1.3, label=dsname(d), color=c)
        ax.set_xscale("log"); ax.set_xticks([2, 4, 8, 16, 32]); ax.set_xticklabels([2, 4, 8, 16, 32])
        ax.set_xlabel("word length $n$ (characters)"); ax.set_title(ttl, fontsize=9)
        ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    axes[0].set_ylabel("AUROC, single-edit errors")
    axes[1].legend(fontsize=6.5, ncol=2, loc="upper right")
    fig.tight_layout(); fig.savefig(f"{P}/figs/real_dilution.pdf"); plt.close(fig)
    # slope summary: short (n<=5) vs long (n>=9) words, mean readout
    dec = []
    for d in DS:
        if ("mean", d) in out and len(out[("mean", d)][1]) >= 2:
            dec.append(out[("mean", d)][1][0] - out[("mean", d)][1][-1])
    tex("dilDecl", str(sum(x > 0 for x in dec))); tex("dilTot", str(len(dec)))
    tex("dilAvgDrop", f"{np.mean(dec):.3f}")


def localisation():
    rows = []
    for d in DS:
        te = load(d)["test"]
        res = {}
        for ro in ("nor", "attn"):
            f = f"{ROOT}/results/scores/main_{d}_full_{ro}-line-kmeans_pi.pt"
            if not os.path.exists(f):
                continue
            pis = torch.load(f, weights_only=False)
            hit, ch, cnt = [], [], 0
            for i, r in enumerate(te):
                if not r["y"]:
                    continue
                sp = sub_positions(r, d)
                if not sp or len(sp) != 1 or r["n"] < 2:
                    continue
                p = np.mean([np.asarray(pi[i], np.float32)[0::2] for pi in pis], 0)
                hit.append(int(np.argmax(p) in sp)); ch.append(1 / r["n"]); cnt += 1
            res[ro] = (np.mean(hit) if hit else np.nan, np.mean(ch) if ch else np.nan, cnt)
        if "nor" in res and res["nor"][2] >= 20:
            rows.append((d, res))
    with open(f"{P}/tables/local.tex", "w") as f:
        for d, res in rows:
            f.write(f"{dsname(d)} & {res['nor'][2]} & {100 * res['nor'][1]:.1f} & {100 * res['attn'][0]:.1f} & {100 * res['nor'][0]:.1f} \\\\\n")
    if rows:
        tex("locAvgSer", f"{100 * np.mean([r[1]['nor'][0] for r in rows]):.1f}")
        tex("locAvgChance", f"{100 * np.mean([r[1]['nor'][1] for r in rows]):.1f}")
        tex("locAvgAttn", f"{100 * np.mean([r[1]['attn'][0] for r in rows]):.1f}")


# ------------------------------------------------------------------ theory figures
def fig_spectrum():
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.5))
    ax = axes[0]
    for n in (4, 8, 16, 32):
        ev = line_graph_spectrum(n)
        num = np.sort(np.linalg.eigvalsh(line_graph_adj(n)))
        ax.plot(np.full(len(ev), n), ev, ls="none", marker="_", ms=11, color="#2a78d6", mew=1.3)
        ax.plot(np.full(len(num), n), num, ls="none", marker=".", ms=2.5, color=INK)
    ax.axhspan(1 - 5 ** 0.5, 0, color="#eda100", alpha=0.18, lw=0)
    ax.axhline(1 + 5 ** 0.5, color="#d03b3b", lw=1, ls="--"); ax.axhline(-2, color="#d03b3b", lw=1, ls="--")
    ax.text(3.2, 1 + 5 ** 0.5 + 0.12, r"$1+\sqrt{5}$", color="#d03b3b", fontsize=8)
    ax.text(9, -0.85, "spectral gap", color=INK2, fontsize=7.5)
    ax.set_xscale("log", base=2); ax.set_xticks([4, 8, 16, 32]); ax.set_xticklabels([4, 8, 16, 32])
    ax.set_xlim(3, 44); ax.set_ylim(-2.4, 3.9)
    ax.set_xlabel("word length $n$"); ax.set_ylabel(r"eigenvalues of $A(\Lambda_n)$")
    ax.set_title("(a) closed form (bars) vs numerical (dots)", fontsize=8.5)
    ax = axes[1]
    ns = np.arange(2, 65)
    gap = []
    for n in ns:
        ev = np.sort(np.linalg.eigvalsh(gcn_norm(line_graph_adj(n))))
        gap.append(1 - ev[-2])
    mu = 2 - 2 * np.cos(np.pi / (2 * ns - 1))
    ax.fill_between(ns, mu / 5, 3 * mu / 2, color="#2a78d6", alpha=0.15, lw=0, label="bounds of Proposition 2.5")
    ax.plot(ns, gap, color="#2a78d6", label=r"$1-\nu_2(S)$")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels([2, 4, 8, 16, 32, 64])
    ax.set_xlabel("word length $n$"); ax.set_title("(b) spectral gap of propagation", fontsize=8.5); ax.legend(fontsize=7)
    ax = axes[2]
    n = 12; m = 2 * n - 1
    S = gcn_norm(line_graph_adj(n))
    for K, c in zip((0, 1, 3, 10, 100), ("#9ec5f4", "#6da7ec", "#2a78d6", "#184f95", "#0d366b")):
        ax.plot(range(m), m * np.linalg.matrix_power(S, K) @ np.ones(m) / m, color=c, lw=1.4, marker="o", ms=2.5, label=f"$K={K}$")
    ax.axhline((5 / 2) ** 0.5, color="#d03b3b", ls="--", lw=1); ax.axhline((2 / 5) ** 0.5, color="#d03b3b", ls="--", lw=1)
    ax.text(0.2, (5 / 2) ** 0.5 + 0.03, r"$\sqrt{\rho}$", color="#d03b3b", fontsize=8)
    ax.text(0.2, (2 / 5) ** 0.5 + 0.03, r"$1/\sqrt{\rho}$", color="#d03b3b", fontsize=8)
    ax.set_ylim(0.5, 2.15); ax.set_xlabel("node index ($n=12$)"); ax.set_title(r"(c) node influence $m\,c_K(v)$", fontsize=8.5)
    ax.legend(fontsize=6.5, ncol=3, loc="upper center")
    fig.tight_layout(); fig.savefig(f"{P}/figs/spectrum.pdf"); plt.close(fig)


def fig_synth(pts):
    A = pd.DataFrame(json.load(open(f"{ROOT}/results/synth_A.json")))
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.7))
    ax = axes[0]
    for delta, c in zip((1.0, 2.0, 3.0, 4.0), ("#9ec5f4", "#5598e7", "#256abf", "#0d366b")):
        a = A[A.delta == delta]
        ax.plot(a.n, a.th_mean_all, color=c, lw=1.4)
        ax.plot(a.n, a.mean_all, ls="none", marker="o", ms=3.5, color=c, label=rf"$\delta={delta:.0f}$")
        ax.plot(a.n, a.gcn_mean, ls="none", marker="x", ms=3.5, color=c)
    ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels([2, 4, 8, 16, 32, 64])
    ax.set_xlabel("word length $n$"); ax.set_ylabel("AUC"); ax.legend(fontsize=7)
    ax.set_title("(a) mean readout: theory (lines),\nMonte Carlo $K{=}0$ (dots), $K{=}3$ (crosses)", fontsize=8)
    ax = axes[1]
    for delta, c in zip((2.0, 3.0, 4.0), ("#5598e7", "#256abf", "#0d366b")):
        a = A[A.delta == delta]
        ax.plot(a.n, a.bayes, color=c, lw=1.8, label=rf"Bayes, $\delta={delta:.0f}$")
        ax.plot(a.n, a.mean_all, color=c, lw=1.2, ls="--")
    ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels([2, 4, 8, 16, 32, 64])
    ax.set_xlabel("word length $n$"); ax.legend(fontsize=7, loc="lower left")
    ax.set_title("(b) Bayes readout (solid)\nvs mean readout (dashed)", fontsize=8)
    ax = axes[2]
    B = pd.DataFrame(json.load(open(f"{ROOT}/results/synth_B.json")))
    piv = (B.assign(gain=B.bayes - B["mean"])).pivot(index="delta", columns="n", values="gain")
    ns = list(piv.columns)
    im = ax.pcolormesh(np.arange(len(ns) + 1) - 0.5, np.r_[piv.index - 0.125, piv.index[-1] + 0.125], piv.values,
                       cmap="Blues", vmin=0, vmax=0.4, rasterized=True)
    ax.plot(range(len(ns)), np.sqrt(2 * np.log(np.array(ns))), color="#d03b3b", lw=1.5, label=r"$\delta=\sqrt{2\log n}$")
    xs = lambda n: np.interp(np.log(n), np.log(ns), range(len(ns)))
    for d, (nb, de) in pts.items():
        ax.plot(xs(nb), max(de, 0.3), marker="o", ms=4.5, color="#eb6834", mec="white", mew=0.6)
    ax.plot([], [], ls="none", marker="o", color="#eb6834", label="benchmarks (measured)")
    ax.set_xticks(range(len(ns))[::2]); ax.set_xticklabels(ns[::2]); ax.grid(False)
    ax.set_xlabel("word length $n$"); ax.set_ylabel(r"node evidence strength $\delta$")
    ax.legend(fontsize=6.5, loc="upper left"); ax.set_title("(c) AUC gain of Bayes over mean", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    fig.tight_layout(); fig.savefig(f"{P}/figs/synth.pdf"); plt.close(fig)
    a = A[(A.delta == 4.0)]
    tex("mcMaxErr", f"{np.abs(A.mean_all - A.th_mean_all).max():.3f}")
    tex("mcBayesLong", f"{float(a[a.n == 64].bayes.iloc[0]):.3f}"); tex("mcMeanLong", f"{float(a[a.n == 64].mean_all.iloc[0]):.3f}")
    if os.path.exists(f"{ROOT}/results/synth_C.json"):
        C = pd.DataFrame(json.load(open(f"{ROOT}/results/synth_C.json")))
        ks = sorted(C.k.unique()); deltas = sorted(C.delta.unique())
        fig, axes = plt.subplots(len(ks), len(deltas), figsize=(2.5 * len(deltas), 2.0 * len(ks)), sharex=True, sharey=True, squeeze=False)
        for i, k in enumerate(ks):
            for j, de in enumerate(deltas):
                ax = axes[i, j]
                for r in RO:
                    g = C[(C.k == k) & (C.delta == de) & (C.readout == r)].groupby("n")["auc"].mean()
                    if len(g):
                        ax.plot(g.index, g.values, color=COL[r], marker=MK[r], ms=4 if r != "nor" else 7, label=RON[r],
                                lw=2.2 if r in ("mean", "nor") else 1.1)
                ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 32]); ax.set_xticklabels([2, 4, 8, 16, 32])
                ax.set_title(rf"$\delta={de:.0f}$, $k={k}$", fontsize=8.5)
                if i == len(ks) - 1:
                    ax.set_xlabel("word length $n$")
                if j == 0:
                    ax.set_ylabel("AUROC")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=8)
        fig.tight_layout(); fig.savefig(f"{P}/figs/synth_learned.pdf"); plt.close(fig)
        g = C.groupby(["delta", "k", "n", "readout"])["auc"].mean().unstack()
        with open(f"{P}/tables/synth_learned.tex", "w") as f:
            f.write("\\begin{tabular}{rrr" + "c" * 5 + "}\n\\toprule\n$\\delta$ & $k$ & $n$ & " + " & ".join(RON[r] for r in RO) + " \\\\\n\\midrule\n")
            for de in (2.0, 4.0, 6.0):
                for k in (25, 200):
                    for n in (8, 32):
                        r = g.loc[(de, k, n)]
                        best = r[RO].max()
                        f.write(f"{de:.0f} & {k} & {n} & " + " & ".join(("\\best{%.3f}" if abs(r[x] - best) < 5e-4 else "%.3f") % r[x] for x in RO) + " \\\\\n")
                if de != 6.0:
                    f.write("\\midrule\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
        tex("synSerStrong", f"{g.loc[(6.0, 200, 32), 'nor']:.3f}"); tex("synMeanStrong", f"{g.loc[(6.0, 200, 32), 'mean']:.3f}")
        tex("synSerWeak", f"{g.loc[(2.0, 200, 32), 'nor']:.3f}"); tex("synMeanWeak", f"{g.loc[(2.0, 200, 32), 'mean']:.3f}")


if __name__ == "__main__":
    print("datasets:", DS)
    pts = datasets_and_regime()
    main_tables(); ablation_tables(); real_dilution(pts); localisation()
    fig_spectrum(); fig_synth(pts)
    with open(f"{P}/numbers.tex", "w") as f:
        for k, v in sorted(NUM.items()):
            f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print(open(f"{P}/numbers.tex").read())
