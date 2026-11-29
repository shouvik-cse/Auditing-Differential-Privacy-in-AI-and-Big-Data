"""Renyi-DP accountant for the Poisson-subsampled Gaussian mechanism
(Mironov 2017; Mironov, Talwar & Zhang 2019), integer orders only, which gives
the exact RDP of the sampled Gaussian at each order."""
import numpy as np
from scipy.special import gammaln, logsumexp

ORDERS = np.concatenate([np.arange(2, 64), np.array([80, 96, 128, 192, 256, 512, 1024])])


def _log_A(q, sigma, alpha):
    k = np.arange(alpha + 1)
    log_binom = gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
    with np.errstate(divide="ignore"):
        terms = (log_binom + k * np.log(q) + (alpha - k) * np.log1p(-q)
                 + (k * k - k) / (2.0 * sigma ** 2))
    return logsumexp(terms)


def rdp(q, sigma, steps, orders=ORDERS):
    if sigma <= 0:
        return np.full(len(orders), np.inf)
    if q == 1.0:
        return steps * np.asarray(orders) / (2 * sigma ** 2)
    return np.array([steps * _log_A(q, sigma, int(a)) / (a - 1) for a in orders])


def compute_epsilon(q, sigma, steps, delta, orders=ORDERS):
    r = rdp(q, sigma, steps, orders)
    eps = r + np.log(1.0 / delta) / (np.asarray(orders) - 1)
    return float(np.min(eps))


def calibrate_sigma(target_eps, q, steps, delta, lo=0.3, hi=60.0, tol=1e-3):
    """Smallest noise multiplier achieving (target_eps, delta)-DP."""
    if compute_epsilon(q, hi, steps, delta) > target_eps:
        raise ValueError("target epsilon unreachable")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if compute_epsilon(q, mid, steps, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi
