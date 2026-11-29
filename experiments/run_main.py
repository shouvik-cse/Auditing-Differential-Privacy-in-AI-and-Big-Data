"""Main experiment: privacy-utility-leakage trade-off.
For each dataset and privacy setting we train K models, each on a random half
of the pool, and attack every model with three membership inference attacks
(loss, modified entropy, online LiRA) using the other K-1 as shadow models.
Output: results/main_raw.csv (one row per target model) and results/main.csv."""
import json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from privaudit import (load_dataset, train_model, calibrate_sigma, compute_epsilon,
                       loss_score, mentr_score, lira_online_scores, attack_metrics,
                       empirical_epsilon_lb)
from privaudit.attacks import logit_conf

K = int(os.environ.get("K", 16))
DELTA = 1e-5
EPS_GRID = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
HP = json.load(open("results/tuned_hparams.json"))
NONPRIV = dict(lr=0.05, batch=64, epochs=60)


def settings(ds):
    hp = {k: HP[ds][k] for k in ("lr", "batch", "epochs", "clip")}
    yield "non-private", dict(NONPRIV)
    yield "weight-decay", dict(NONPRIV, weight_decay=5e-3)
    yield "clip-only", dict(hp, sigma=0.0)
    for e in EPS_GRID:
        yield f"dp-eps{e:g}", dict(hp, target_eps=e)


def run(ds, seed=0):
    Xp, yp, Xt, yt, c = load_dataset(ds, seed=seed)
    n_pool = len(Xp)
    rng = np.random.default_rng(seed + 1000)
    keep = np.zeros((K, n_pool), bool)
    for k in range(K):                                   # balanced halves
        keep[k, rng.permutation(n_pool)[: n_pool // 2]] = True
    n = n_pool // 2
    rows = []
    for name, cfg in settings(ds):
        t0 = time.time()
        cfg = dict(cfg)
        target_eps = cfg.pop("target_eps", None)
        if target_eps is not None:
            q = cfg["batch"] / n
            T = int(np.ceil(cfg["epochs"] / q))
            cfg["sigma"] = calibrate_sigma(target_eps, q, T, DELTA)
        phi = np.zeros((K, n_pool)); logits_all = []
        test_acc, train_acc = [], []
        for k in range(K):
            m, q, T = train_model(Xp[keep[k]], yp[keep[k]], c, seed=seed * 100 + k, **cfg)
            lg = m.logits(Xp)
            pr = m.predict_proba(Xp)
            logits_all.append(lg)
            phi[k] = logit_conf(lg, yp)
            test_acc.append((m.predict_proba(Xt).argmax(1) == yt).mean())
            train_acc.append((pr[keep[k]].argmax(1) == yp[keep[k]]).mean())
        eps_th = (compute_epsilon(q, cfg["sigma"], T, DELTA)
                  if cfg.get("sigma", 0) > 0 else np.inf)
        for k in range(K):
            mem = keep[k].astype(int)
            scores = {"loss": loss_score(logits_all[k], yp),
                      "mentr": mentr_score(logits_all[k], yp),
                      "lira": lira_online_scores(phi, keep, k)}
            for att, s in scores.items():
                met = attack_metrics(s, mem)
                rows.append(dict(dataset=ds, setting=name, eps_theory=eps_th,
                                 sigma=cfg.get("sigma", 0.0), model=k, attack=att,
                                 test_acc=test_acc[k], train_acc=train_acc[k],
                                 eps_emp=empirical_epsilon_lb(s, mem, DELTA), **met))
        print(f"{ds:14s} {name:13s} eps={eps_th:7.2f} test={np.mean(test_acc):.3f} "
              f"train={np.mean(train_acc):.3f} ({time.time()-t0:.1f}s)", flush=True)
    return rows


if __name__ == "__main__":
    rows = []
    for ds in ["breast_cancer", "digits", "synthetic"]:
        rows += run(ds)
    df = pd.DataFrame(rows)
    df.to_csv("results/main_raw.csv", index=False)
    agg = df.groupby(["dataset", "setting", "attack"], sort=False).agg(
        eps_theory=("eps_theory", "first"), sigma=("sigma", "first"),
        test_acc=("test_acc", "mean"), test_acc_sd=("test_acc", "std"),
        train_acc=("train_acc", "mean"), auc=("auc", "mean"), auc_sd=("auc", "std"),
        adv=("adv", "mean"), tpr1=("tpr@0.01", "mean"), tpr01=("tpr@0.001", "mean"),
        eps_emp=("eps_emp", "mean"), eps_emp_max=("eps_emp", "max")).reset_index()
    agg.to_csv("results/main.csv", index=False)
    print(agg.round(3).to_string())
