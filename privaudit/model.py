"""One-hidden-layer ReLU MLP with softmax output, written in NumPy.

The key trick for fast DP-SGD: for a dense layer the per-example gradient is
an outer product x_i u_i^T, whose Frobenius norm is ||x_i|| * ||u_i||. So we
get exact per-example gradient norms without ever materialising per-example
gradient tensors, then form the clipped sum as X^T (c * U)."""
import numpy as np


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class MLP:
    def __init__(self, d, h, c, rng):
        self.W1 = rng.normal(0, np.sqrt(2.0 / d), (d, h))
        self.b1 = np.zeros(h)
        self.W2 = rng.normal(0, np.sqrt(1.0 / h), (h, c))
        self.b2 = np.zeros(c)

    @property
    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(z1, 0)
        return z1, a1, a1 @ self.W2 + self.b2

    def predict_proba(self, X, bs=4096):
        out = [softmax(self.forward(X[i:i + bs])[2]) for i in range(0, len(X), bs)]
        return np.vstack(out)

    def logits(self, X):
        return self.forward(X)[2]

    def clipped_grad_sum(self, X, y, clip):
        """Sum over the batch of per-example gradients, each clipped to L2
        norm <= clip (clip=None means no clipping). Returns grads, count."""
        z1, a1, z2 = self.forward(X)
        p = softmax(z2)
        dz2 = p.copy()
        dz2[np.arange(len(y)), y] -= 1.0                  # (B, c)
        dz1 = (dz2 @ self.W2.T) * (z1 > 0)                # (B, h)
        if clip is None:
            scale = np.ones(len(y))
        else:
            # exact per-example squared norms of all four parameter blocks
            sq = ((X ** 2).sum(1) + 1.0) * (dz1 ** 2).sum(1) \
                + ((a1 ** 2).sum(1) + 1.0) * (dz2 ** 2).sum(1)
            scale = np.minimum(1.0, clip / (np.sqrt(sq) + 1e-12))
        u1, u2 = dz1 * scale[:, None], dz2 * scale[:, None]
        return [X.T @ u1, u1.sum(0), a1.T @ u2, u2.sum(0)]
