"""Select DP-SGD hyperparameters per dataset on a validation split of the
pool (never the test set). Output: results/tuned_hparams.json"""
import itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from privaudit import load_dataset, train_model, calibrate_sigma

DELTA = 1e-5
GRID = dict(lr=[0.02, 0.05, 0.1], batch=[32, 128], epochs=[20, 60], clip=[0.5, 2.0])
out = {}
for ds in ["breast_cancer", "digits", "synthetic"]:
    Xp, yp, _, _, c = load_dataset(ds, seed=0)
    perm = np.random.default_rng(123).permutation(len(Xp))
    tr, va = perm[: len(Xp) // 2], perm[len(Xp) // 2:]
    n = len(tr)
    best = None
    for lr, B, E, C in itertools.product(*GRID.values()):
        accs = []
        for eps in (1.0, 4.0):
            q = B / n
            T = int(np.ceil(E / q))
            s = calibrate_sigma(eps, q, T, DELTA)
            for seed in range(2):
                m, _, _ = train_model(Xp[tr], yp[tr], c, epochs=E, batch=B, lr=lr,
                                      clip=C, sigma=s, seed=seed)
                accs.append((m.predict_proba(Xp[va]).argmax(1) == yp[va]).mean())
        score = float(np.mean(accs))
        if best is None or score > best[0]:
            best = (score, dict(lr=lr, batch=B, epochs=E, clip=C))
    out[ds] = best[1] | {"val_acc_mean_eps1_eps4": round(best[0], 4)}
    print(ds, out[ds], flush=True)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/tuned_hparams.json", "w"), indent=2)
