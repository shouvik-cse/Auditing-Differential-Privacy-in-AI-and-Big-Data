"""Membership inference scores. Convention: a higher score means the attacker
believes the point is more likely to be a training member."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

EPS = 1e-12


def _log_probs(logits):
    """log p_j and log(1 - p_j) for every class, computed from the per-class
    log-odds phi_j = z_j - logsumexp_{k != j} z_k, so that very confident
    predictions (p ~ 1 - 1e-30) are not rounded into ties."""
    z = logits - logits.max(1, keepdims=True)
    c = z.shape[1]
    phi = np.empty_like(z)
    for j in range(c):
        phi[:, j] = z[:, j] - logsumexp(np.delete(z, j, axis=1), axis=1)
    return -np.logaddexp(0.0, -phi), -np.logaddexp(0.0, phi)


def loss_score(logits, y):
    """Yeom et al. (2018): members have lower cross-entropy loss."""
    logp, _ = _log_probs(logits)
    return logp[np.arange(len(y)), y]


def mentr_score(logits, y):
    """Modified prediction entropy of Song & Mittal (2021), in log-space."""
    logp, log1mp = _log_probs(logits)
    p, r = np.exp(logp), np.arange(len(y))
    m = -(1 - p[r, y]) * logp[r, y]          # -(1-p_y) log p_y
    other = -p * log1mp                      # -p_j log(1-p_j)
    other[r, y] = 0.0
    m = m + other.sum(1)
    return -m


def logit_conf(logits, y):
    """Numerically stable phi = log p_y - log(1 - p_y) used by LiRA."""
    z = logits - logits.max(1, keepdims=True)
    zy = z[np.arange(len(y)), y]
    z_other = z.copy()
    z_other[np.arange(len(y)), y] = -np.inf
    m = z_other.max(1, keepdims=True)
    log_other = (m[:, 0] + np.log(np.exp(z_other - m).sum(1)))
    return zy - log_other


def lira_online_scores(phi, keep, target):
    """Online LiRA (Carlini et al. 2022).
    phi:  (K, n) logit-scaled confidences of every model on every pool point
    keep: (K, n) boolean membership matrix
    target: index of the model under attack; all other models are shadows."""
    sh = np.ones(len(phi), bool)
    sh[target] = False
    P, M = phi[sh], keep[sh]
    nan_in = np.where(M, P, np.nan)
    nan_out = np.where(~M, P, np.nan)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu_in, mu_out = np.nanmean(nan_in, 0), np.nanmean(nan_out, 0)
    # a point that is never IN (or never OUT) for any shadow model falls back
    # to the global IN (OUT) mean
    mu_in = np.where(np.isnan(mu_in), np.nanmean(nan_in), mu_in)
    mu_out = np.where(np.isnan(mu_out), np.nanmean(nan_out), mu_out)
    # global (fixed) variance is more stable with few shadow models
    sd_in = np.nanstd(nan_in) + 1e-6
    sd_out = np.nanstd(nan_out) + 1e-6
    x = phi[target]
    return norm.logpdf(x, mu_in, sd_in) - norm.logpdf(x, mu_out, sd_out)
