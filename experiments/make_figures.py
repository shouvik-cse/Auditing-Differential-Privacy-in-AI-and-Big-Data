"""Generate all paper figures (PDF + PNG) from results/*.csv. The ROC figure
re-trains the synthetic-task models for a handful of settings to obtain raw
LiRA scores."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from privaudit import load_dataset, train_model, calibrate_sigma, lira_online_scores
from privaudit.attacks import logit_conf

# validated categorical palette, used in fixed order
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 4,
    "savefig.bbox": "tight", "savefig.dpi": 300})
os.makedirs("figures", exist_ok=True)
DS = {"breast_cancer": "Breast Cancer", "digits": "Digits", "synthetic": "Synthetic"}


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf"); fig.savefig(f"figures/{name}.png")
    plt.close(fig)


main = pd.read_csv("results/main.csv")
dp = main[main.setting.str.startswith("dp-")].copy()
dp["eps"] = dp.setting.str.replace("dp-eps", "").astype(float)

# Fig 1: privacy-utility
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
for ax, (ds, lab) in zip(axes, DS.items()):
    d = dp[(dp.dataset == ds) & (dp.attack == "loss")].sort_values("eps")
    ax.errorbar(d.eps, d.test_acc, yerr=d.test_acc_sd, color=C[0], marker="o",
                capsize=2, label="DP-SGD")
    for i, (s, ls) in enumerate([("non-private", "--"), ("clip-only", ":")]):
        v = main[(main.dataset == ds) & (main.setting == s) & (main.attack == "loss")].test_acc.iloc[0]
        ax.axhline(v, color=C[i + 1], ls=ls, lw=1.2, label=s)
    ax.set_xscale("log", base=2); ax.set_xticks([0.5, 1, 2, 4, 8, 16])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
    ax.set_title(lab); ax.set_xlabel(r"privacy budget $\varepsilon$")
axes[0].set_ylabel("test accuracy")
axes[0].legend(frameon=False, loc="lower right")
save(fig, "fig1_privacy_utility")

# Fig 2: LiRA leakage vs epsilon (AUC and TPR at 1% FPR)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
for i, (ds, lab) in enumerate(DS.items()):
    d = dp[(dp.dataset == ds) & (dp.attack == "lira")].sort_values("eps")
    npv = main[(main.dataset == ds) & (main.setting == "non-private") & (main.attack == "lira")]
    for ax, col in zip(axes, ["auc", "tpr1"]):
        ax.plot(d.eps, d[col], color=C[i], marker="o", label=lab)
        ax.scatter([32], npv[col], color=C[i], marker="*", s=40, zorder=3)
for ax, yl, ref in zip(axes, ["LiRA AUC", "LiRA TPR @ 1% FPR"], [0.5, 0.01]):
    ax.axhline(ref, color=MUTED, ls="--", lw=0.9)
    ax.set_xscale("log", base=2); ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16", r"$\infty$"])
    ax.set_xlabel(r"privacy budget $\varepsilon$ ($\infty$ = non-private, $\star$)")
    ax.set_ylabel(yl)
axes[1].set_yscale("log")
axes[0].text(20, 0.497, "chance", color=MUTED, fontsize=6.5, va="top", ha="center")
axes[0].legend(frameon=False, loc="upper left")
save(fig, "fig2_leakage_vs_eps")

# Fig 3: log-log ROC of LiRA on the synthetic task
HP = json.load(open("results/tuned_hparams.json"))["synthetic"]
HP = {k: HP[k] for k in ("lr", "batch", "epochs", "clip")}
Xp, yp, _, _, c = load_dataset("synthetic", seed=0)
K, n_pool = 16, len(Xp); n = n_pool // 2
rng = np.random.default_rng(1000)
keep = np.zeros((K, n_pool), bool)
for k in range(K):
    keep[k, rng.permutation(n_pool)[:n]] = True
cfgs = [("non-private", dict(lr=0.05, batch=64, epochs=60)),
        ("weight decay", dict(lr=0.05, batch=64, epochs=60, weight_decay=5e-3)),
        ("clip-only", dict(HP, sigma=0.0))]
for e in (16.0, 4.0, 1.0):
    q = HP["batch"] / n; T = int(np.ceil(HP["epochs"] / q))
    cfgs.append((rf"DP $\varepsilon$={e:g}", dict(HP, sigma=calibrate_sigma(e, q, T, 1e-5))))
fig, ax = plt.subplots(figsize=(3.4, 2.7))
for i, (lab, cfg) in enumerate(cfgs):
    phi = np.zeros((K, n_pool))
    for k in range(K):
        m, _, _ = train_model(Xp[keep[k]], yp[keep[k]], c, seed=k, **cfg)
        phi[k] = logit_conf(m.logits(Xp), yp)
    fprs = np.logspace(-3, 0, 200); tprs = []
    for k in range(K):
        f, t, _ = roc_curve(keep[k].astype(int), lira_online_scores(phi, keep, k))
        tprs.append(np.interp(fprs, f, t))
    ax.plot(fprs, np.mean(tprs, 0), color=C[i], lw=1.4, label=lab)
ax.plot([1e-3, 1], [1e-3, 1], color=MUTED, ls="--", lw=0.9)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(1e-3, 1)
ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
ax.legend(frameon=False, loc="lower right")
save(fig, "fig3_roc_synthetic")

# Fig 4: scale experiment
sc = pd.read_csv("results/scale.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
for i, s in enumerate(["non-private", "dp-eps4", "dp-eps1"]):
    d = sc[sc.setting == s]
    lab = {"non-private": "non-private", "dp-eps4": r"DP $\varepsilon$=4", "dp-eps1": r"DP $\varepsilon$=1"}[s]
    axes[0].errorbar(d.n_train, d.test_acc, yerr=d.test_acc_sd, color=C[i], marker="o", capsize=2, label=lab)
    axes[1].plot(d.n_train, d.auc, color=C[i], marker="o", label=lab)
axes[1].axhline(0.5, color=MUTED, ls="--", lw=0.9)
for ax, yl in zip(axes, ["test accuracy", "LiRA AUC"]):
    ax.set_xscale("log"); ax.set_xlabel("training-set size $n$"); ax.set_ylabel(yl)
    ax.set_xticks([250, 1000, 4000, 16000]); ax.set_xticklabels(["250", "1k", "4k", "16k"])
axes[0].legend(frameon=False, loc="lower right")
save(fig, "fig4_scale")
print("figures written")
