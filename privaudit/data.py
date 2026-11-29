"""Dataset loading. Every dataset is split into a disjoint *pool* (from which
target/shadow training sets are drawn, so each pool point is a member of
roughly half of the models) and a held-out *test* set used for utility."""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, make_classification


def _standardise(X, ref):
    mu, sd = ref.mean(0), ref.std(0) + 1e-8
    return (X - mu) / sd


def load_dataset(name, pool_size=None, seed=0):
    rng = np.random.default_rng(seed)
    if name == "breast_cancer":
        d = load_breast_cancer()
        X, y = d.data.astype(np.float64), d.target.astype(np.int64)
        n_test = 169
    elif name == "digits":
        d = load_digits()
        X, y = d.data.astype(np.float64) / 16.0, d.target.astype(np.int64)
        n_test = 497
    elif name.startswith("synthetic"):
        # High-dimensional tabular data with 5% label noise: a stand-in for
        # large, noisy, user-level records in big-data pipelines.
        n_pool = pool_size or 2000
        n_test = 2000
        X, y = make_classification(
            n_samples=n_pool + n_test, n_features=40, n_informative=12,
            n_redundant=8, n_classes=4, n_clusters_per_class=2,
            flip_y=0.05, class_sep=1.0, random_state=seed)
        X = X.astype(np.float64)
    else:
        raise ValueError(name)

    idx = rng.permutation(len(X))
    test_idx, pool_idx = idx[:n_test], idx[n_test:]
    if pool_size is not None:
        pool_idx = pool_idx[:pool_size]
    # Normalisation statistics are taken from the held-out test split, which
    # we treat as public data, so no statistic is computed on member records.
    if name != "digits":
        X = _standardise(X, X[test_idx])
    n_classes = int(y.max() + 1)
    return (X[pool_idx], y[pool_idx], X[test_idx], y[test_idx], n_classes)
