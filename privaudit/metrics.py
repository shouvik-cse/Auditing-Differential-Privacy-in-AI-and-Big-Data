"""Attack metrics, including TPR at low FPR (Carlini et al. 2022) and a
Clopper-Pearson-based empirical lower bound on epsilon (Jagielski et al. 2020;
Nasr et al. 2021)."""
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score, roc_curve


def attack_metrics(scores, members):
    fpr, tpr, _ = roc_curve(members, scores)
    out = {
        "auc": roc_auc_score(members, scores),
        "adv": float(np.max(tpr - fpr)),               # membership advantage
        "acc": float(0.5 + 0.5 * np.max(tpr - fpr)),   # balanced attack acc
    }
    for f in (0.01, 0.001):
        out[f"tpr@{f}"] = float(np.interp(f, fpr, tpr))
    return out


def _cp(k, n, a):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def _eps_point(tpr, fpr, delta):
    c = []
    if fpr > 0 and tpr - delta > 0:
        c.append(np.log((tpr - delta) / fpr))
    if 1 - tpr > 0 and 1 - fpr - delta > 0:
        c.append(np.log((1 - fpr - delta) / (1 - tpr)))
    return max(c) if c else 0.0


def empirical_epsilon_lb(scores, members, delta=1e-5, alpha=0.05, n_thr=100, seed=0):
    """Heuristic empirical privacy-leakage estimate (in the spirit of
    Jayaraman & Evans 2019 and Jagielski et al. 2020). The decision threshold
    is chosen on a random half of the points; on the other half, Clopper-
    Pearson (1-alpha) bounds on TPR and FPR are inverted through the
    (eps, delta)-DP hypothesis-testing constraint. Selecting the threshold on
    held-out points avoids the optimistic bias of a max over thresholds."""
    rng = np.random.default_rng(seed)
    sel = rng.random(len(scores)) < 0.5
    s_sel, m_sel = scores[sel], members[sel]
    s_ev, m_ev = scores[~sel], members[~sel]
    best_t, best_v = None, -1.0
    for t in np.quantile(s_sel, np.linspace(0.02, 0.98, n_thr)):
        pred = s_sel >= t
        tpr = pred[m_sel == 1].mean()
        fpr = pred[m_sel == 0].mean()
        v = _eps_point(tpr, fpr, delta)
        if v > best_v:
            best_t, best_v = t, v
    pred = s_ev >= best_t
    n_in, n_out = int((m_ev == 1).sum()), int((m_ev == 0).sum())
    tp, fp = int(pred[m_ev == 1].sum()), int(pred[m_ev == 0].sum())
    tpr_lo, _ = _cp(tp, n_in, alpha)
    _, fpr_hi = _cp(fp, n_out, alpha)
    c = []
    if fpr_hi > 0 and tpr_lo - delta > 0:
        c.append(np.log((tpr_lo - delta) / fpr_hi))
    # complementary test: P[s < t | out] <= e^eps P[s < t | in] + delta,
    # lower-bounded with TNR_lo = 1 - fpr_hi and FNR_hi = 1 - tpr_lo
    if 1 - tpr_lo > 0 and 1 - fpr_hi - delta > 0:
        c.append(np.log((1 - fpr_hi - delta) / (1 - tpr_lo)))
    return float(max([0.0] + c))
