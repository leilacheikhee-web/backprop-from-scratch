"""A small neural network in NumPy with every backward pass written by hand.

No autograd. Each layer stores what its backward pass needs during forward,
and backward returns the gradient with respect to the layer's input.
"""
import numpy as np


class Linear:
    """y = x @ W + b, with x of shape (N, d_in) and W of shape (d_in, d_out)."""

    def __init__(self, d_in, d_out, rng, dtype=np.float64):
        # He initialisation, suited to ReLU layers.
        self.W = (rng.standard_normal((d_in, d_out)) * np.sqrt(2.0 / d_in)).astype(dtype)
        self.b = np.zeros(d_out, dtype=dtype)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dy):
        # dL/dW = x^T dy, dL/db = sum of dy over the batch, dL/dx = dy W^T
        self.dW = self.x.T @ dy
        self.db = dy.sum(axis=0)
        return dy @ self.W.T

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dy):
        # The derivative is 1 where the input was positive and 0 elsewhere.
        return dy * self.mask

    def params(self):
        return []


def log_softmax(z):
    """Stable log-softmax: subtract the row max before exp, like a softmax kernel does."""
    m = z.max(axis=1, keepdims=True)
    s = z - m
    return s - np.log(np.exp(s).sum(axis=1, keepdims=True))


class SoftmaxCrossEntropy:
    """Mean cross-entropy of softmax(z) against integer labels, fused.

    Fusing the two gives the short gradient dL/dz = (softmax(z) - onehot(y)) / N,
    and avoids taking the log of a probability that underflowed to 0.
    """

    def __init__(self):
        self.p = None
        self.y = None

    def forward(self, z, y):
        lp = log_softmax(z)
        self.p = np.exp(lp)
        self.y = y
        n = z.shape[0]
        return -lp[np.arange(n), y].mean()

    def backward(self):
        n = self.p.shape[0]
        dz = self.p.copy()
        dz[np.arange(n), self.y] -= 1.0
        return dz / n


class MLP:
    def __init__(self, sizes, seed=0, dtype=np.float64):
        rng = np.random.default_rng(seed)
        self.layers = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            self.layers.append(Linear(a, b, rng, dtype))
            if i < len(sizes) - 2:
                self.layers.append(ReLU())
        self.loss_fn = SoftmaxCrossEntropy()

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def loss(self, x, y):
        return self.loss_fn.forward(self.forward(x), y)

    def backward(self):
        d = self.loss_fn.backward()
        for layer in reversed(self.layers):
            d = layer.backward(d)
        return d

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def predict(self, x):
        return self.forward(x).argmax(axis=1)


class Adam:
    """Adam (Kingma and Ba, 2015), written out step by step."""

    def __init__(self, model, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.model, self.lr, self.b1, self.b2, self.eps = model, lr, b1, b2, eps
        self.t = 0
        self.m = [np.zeros_like(p) for p, _ in model.params()]
        self.v = [np.zeros_like(p) for p, _ in model.params()]

    def step(self):
        self.t += 1
        for i, (p, g) in enumerate(self.model.params()):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            m_hat = self.m[i] / (1 - self.b1 ** self.t)
            v_hat = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)  # in place, so the layer sees it
