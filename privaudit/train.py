"""Training loop: non-private SGD or DP-SGD (Abadi et al. 2016) with Poisson
sampling, per-example clipping and Gaussian noise; momentum is applied to the
privatised gradient, which is post-processing and costs no privacy."""
import numpy as np
from .model import MLP


def train_model(X, y, n_classes, *, hidden=64, epochs=60, batch=64, lr=0.1,
                momentum=0.9, weight_decay=0.0, clip=None, sigma=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    model = MLP(d, hidden, n_classes, rng)
    q = min(1.0, batch / n)
    steps = int(np.ceil(epochs / q))
    vel = [np.zeros_like(p) for p in model.params]
    private = clip is not None
    for _ in range(steps):
        if private:
            mask = rng.random(n) < q                      # Poisson sampling
            idx = np.flatnonzero(mask)
        else:
            idx = rng.choice(n, size=min(batch, n), replace=False)
        if len(idx) == 0:
            grads = [np.zeros_like(p) for p in model.params]
        else:
            grads = model.clipped_grad_sum(X[idx], y[idx], clip)
        denom = batch if private else max(len(idx), 1)
        for i, (p, g) in enumerate(zip(model.params, grads)):
            if private and sigma > 0:
                g = g + rng.normal(0.0, sigma * clip, size=g.shape)
            g = g / denom
            if weight_decay:
                g = g + weight_decay * p
            vel[i] = momentum * vel[i] + g
            p -= lr * vel[i]
    return model, q, steps
