"""Scale experiment ("privacy is cheaper with big data"): on the synthetic
task, vary the training-set size n and measure utility and LiRA leakage for
non-private training and DP-SGD at fixed epsilon. Output: results/scale.csv"""
import json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from privaudit import (load_dataset, train_model, calibrate_sigma, compute_epsilon,
                       lira_online_scores, attack_metrics, empirical_epsilon_lb)
from privaudit.attacks import logit_conf

K, DELTA = 8, 1e-5
HP = json.load(open("results/tuned_hparams.json"))["synthetic"]
HP = {k: HP[k] for k in ("lr", "batch", "epochs", "clip")}
rows = []
for pool in [500, 2000, 8000, 32000]:
    Xp, yp, Xt, yt, c = load_dataset("synthetic", pool_size=pool, seed=0)
    n = pool // 2
    rng = np.random.default_rng(7)
    keep = np.zeros((K, pool), bool)
    for k in range(K):
        keep[k, rng.permutation(pool)[:n]] = True
    for name, eps in [("non-private", None), ("dp-eps1", 1.0), ("dp-eps4", 4.0)]:
        t0 = time.time()
        if eps is None:
            cfg = dict(lr=0.05, batch=64, epochs=60)
        else:
            q = HP["batch"] / n
            T = int(np.ceil(HP["epochs"] / q))
            cfg = dict(HP, sigma=calibrate_sigma(eps, q, T, DELTA))
        phi = np.zeros((K, pool)); accs = []
        for k in range(K):
            m, q, T = train_model(Xp[keep[k]], yp[keep[k]], c, seed=k, **cfg)
            phi[k] = logit_conf(m.logits(Xp), yp)
            accs.append((m.predict_proba(Xt).argmax(1) == yt).mean())
        for k in range(K):
            s = lira_online_scores(phi, keep, k)
            met = attack_metrics(s, keep[k].astype(int))
            rows.append(dict(n_train=n, setting=name, eps=eps if eps else np.inf,
                             sigma=cfg.get("sigma", 0.0), test_acc=accs[k],
                             eps_emp=empirical_epsilon_lb(s, keep[k].astype(int), DELTA),
                             **met))
        print(f"n={n:6d} {name:12s} sigma={cfg.get('sigma',0):6.2f} "
              f"acc={np.mean(accs):.3f} auc={np.mean([r['auc'] for r in rows[-K:]]):.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
df = pd.DataFrame(rows)
df.to_csv("results/scale_raw.csv", index=False)
agg = df.groupby(["n_train", "setting"], sort=False).agg(
    sigma=("sigma", "first"), test_acc=("test_acc", "mean"), test_acc_sd=("test_acc", "std"),
    auc=("auc", "mean"), auc_sd=("auc", "std"), adv=("adv", "mean"),
    tpr1=("tpr@0.01", "mean"), tpr01=("tpr@0.001", "mean"), eps_emp=("eps_emp", "mean")).reset_index()
agg.to_csv("results/scale.csv", index=False)
print(agg.round(3).to_string())
