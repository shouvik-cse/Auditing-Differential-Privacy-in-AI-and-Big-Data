"""Unit tests for the privaudit library. They check the correctness claims
made in the paper: exact per-example clipping, correct gradients, a correct
privacy accountant, and a sound empirical-epsilon estimator."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from privaudit import (MLP, attack_metrics, calibrate_sigma, compute_epsilon,
                       empirical_epsilon_lb, lira_online_scores, load_dataset,
                       loss_score, mentr_score, train_model)
from privaudit.attacks import logit_conf
from privaudit.model import softmax


@pytest.fixture
def small_model():
    rng = np.random.default_rng(0)
    model = MLP(5, 7, 3, rng)
    X = rng.normal(size=(6, 5))
    y = np.array([0, 2, 1, 2, 0, 1])
    return model, X, y


# ---------------------------------------------------------------- model
def test_clipped_sum_matches_brute_force(small_model):
    model, X, y = small_model
    clip = 0.5
    expected = [np.zeros_like(p) for p in model.params]
    for i in range(len(y)):
        g = model.clipped_grad_sum(X[i:i + 1], y[i:i + 1], None)
        norm = np.sqrt(sum((a ** 2).sum() for a in g))
        scale = min(1.0, clip / norm)
        expected = [e + scale * a for e, a in zip(expected, g)]
    got = model.clipped_grad_sum(X, y, clip)
    for e, a in zip(expected, got):
        np.testing.assert_allclose(a, e, atol=1e-10)


def test_each_clipped_gradient_has_norm_at_most_clip(small_model):
    model, X, y = small_model
    for i in range(len(y)):
        g = model.clipped_grad_sum(X[i:i + 1], y[i:i + 1], 0.1)
        assert np.sqrt(sum((a ** 2).sum() for a in g)) <= 0.1 + 1e-9


def test_gradient_matches_finite_differences(small_model):
    model, X, y = small_model

    def loss():
        p = softmax(model.logits(X))
        return -np.log(p[np.arange(len(y)), y]).sum()

    grads = model.clipped_grad_sum(X, y, None)
    eps = 1e-6
    for p, g in zip(model.params, grads):
        idx = tuple(0 for _ in p.shape)
        p[idx] += eps
        up = loss()
        p[idx] -= 2 * eps
        down = loss()
        p[idx] += eps
        assert (up - down) / (2 * eps) == pytest.approx(g[idx], rel=1e-5, abs=1e-7)


# ----------------------------------------------------------- accountant
def test_accountant_matches_published_mnist_value():
    # Abadi et al. (2016) MNIST setting; TF-Privacy reports epsilon ~ 3.0
    eps = compute_epsilon(256 / 60000, 1.1, int(60 * 60000 / 256), 1e-5)
    assert 2.9 < eps < 3.1


def test_more_noise_gives_smaller_epsilon():
    e1 = compute_epsilon(0.01, 0.8, 1000, 1e-5)
    e2 = compute_epsilon(0.01, 1.6, 1000, 1e-5)
    assert e2 < e1


def test_calibrated_sigma_meets_target():
    q, steps = 128 / 1000, 500
    for target in (0.5, 1.0, 4.0):
        sigma = calibrate_sigma(target, q, steps, 1e-5)
        assert compute_epsilon(q, sigma, steps, 1e-5) <= target + 1e-6


# -------------------------------------------------------------- attacks
def test_saturated_predictions_are_not_ties():
    logits = np.array([[50.0, 0, 0], [80.0, 0, 0], [0, 1, 0]])
    y = np.array([0, 0, 0])
    loss = loss_score(logits, y)
    mentr = mentr_score(logits, y)
    assert loss[1] > loss[0] > loss[2]
    assert mentr[1] > mentr[0] > mentr[2]


def test_attack_scores_rank_confident_points_higher():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 400)
    logits = rng.normal(size=(400, 3))
    members = rng.integers(0, 2, 400)
    logits[np.arange(400), y] += 4.0 * members   # members get confident
    assert roc_auc_score(members, loss_score(logits, y)) > 0.9
    assert roc_auc_score(members, mentr_score(logits, y)) > 0.9


def test_lira_detects_planted_membership_signal():
    rng = np.random.default_rng(2)
    K, n = 16, 300
    keep = rng.random((K, n)) < 0.5
    base = rng.normal(size=n)
    phi = base + 2.0 * keep + 0.3 * rng.normal(size=(K, n))
    scores = lira_online_scores(phi, keep, 0)
    assert np.isfinite(scores).all()
    assert roc_auc_score(keep[0], scores) > 0.9


def test_logit_conf_is_log_odds():
    logits = np.array([[2.0, 0.5, -1.0]])
    p = softmax(logits)[0, 0]
    assert logit_conf(logits, np.array([0]))[0] == pytest.approx(np.log(p / (1 - p)))


# -------------------------------------------------------------- metrics
def test_empirical_epsilon_is_zero_for_random_scores():
    rng = np.random.default_rng(0)
    for seed in range(5):
        s = rng.normal(size=2000)
        m = rng.integers(0, 2, 2000)
        assert empirical_epsilon_lb(s, m, seed=seed) < 0.1


def test_empirical_epsilon_is_large_for_perfect_attack():
    m = np.repeat([0, 1], 1000)
    assert empirical_epsilon_lb(m.astype(float), m) > 3.0


def test_attack_metrics_on_perfect_attack():
    m = np.repeat([0, 1], 500)
    out = attack_metrics(m.astype(float), m)
    assert out["auc"] == pytest.approx(1.0)
    assert out["tpr@0.01"] == pytest.approx(1.0)


# ----------------------------------------------------- end-to-end smoke
def test_dp_training_learns_breast_cancer():
    Xp, yp, Xt, yt, c = load_dataset("breast_cancer", seed=0)
    n = len(Xp)
    q, epochs = 32 / n, 10
    sigma = calibrate_sigma(4.0, q, int(np.ceil(epochs / q)), 1e-5)
    model, q_used, steps = train_model(Xp, yp, c, epochs=epochs, batch=32, lr=0.05,
                                       clip=1.0, sigma=sigma, seed=0)
    assert compute_epsilon(q_used, sigma, steps, 1e-5) <= 4.0 + 1e-6
    acc = (model.predict_proba(Xt).argmax(1) == yt).mean()
    assert acc > 0.85
