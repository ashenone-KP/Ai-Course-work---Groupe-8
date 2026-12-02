"""Our own neural network in numpy: a fully connected network trained with backpropagation.

Run  python -m part2_nn.nn  to check the gradients and that training works.
"""
import numpy as np

# each activation is stored as (f, derivative). The derivative is written using the output
# y = f(x) instead of x, so backprop only needs the outputs we already saved in forward()
ACTIVATIONS = {
    "tanh": (np.tanh, lambda y: 1.0 - y ** 2),
    "relu": (lambda x: np.maximum(x, 0.0), lambda y: (y > 0).astype(float)),
    "sigmoid": (lambda x: 1.0 / (1.0 + np.exp(-x)), lambda y: y * (1.0 - y)),
    "linear": (lambda x: x, lambda y: np.ones_like(y)),
}


class MLP:
    """Multi-layer perceptron. sizes = [inputs, hidden layers..., outputs].

    All the hidden layers use the `hidden` activation and the last layer uses `output`.
    The weights start random, with He initialisation for relu (variance 2/n_in) and Xavier
    for the others (variance 2/(n_in + n_out)), so the signal doesn't die out or blow up
    at the start of training.
    """

    def __init__(self, sizes, hidden="tanh", output="tanh", seed=0):
        if hidden not in ACTIVATIONS or output not in ACTIVATIONS:
            raise ValueError(f"activations must be one of {list(ACTIVATIONS)}")
        rng = np.random.default_rng(seed)
        self.sizes, self.hidden, self.output = list(sizes), hidden, output
        self.params = []                                   # W0, b0, W1, b1, ...
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            act = output if i == len(sizes) - 2 else hidden
            std = np.sqrt(2.0 / n_in) if act == "relu" else np.sqrt(2.0 / (n_in + n_out))
            self.params += [rng.normal(0.0, std, (n_in, n_out)), np.zeros(n_out)]
        self.grads = [np.zeros_like(p) for p in self.params]

    def _acts(self):
        """Activation name of each layer (`hidden` for the hidden layers, `output` for the last one)."""
        n = len(self.sizes) - 1
        return [self.output if i == n - 1 else self.hidden for i in range(n)]

    def forward(self, X):
        """Forward pass for a batch X of shape (n, n_in). Saves every layer's output for backward()."""
        self.outs = [np.asarray(X, dtype=float)]
        for i, act in enumerate(self._acts()):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            self.outs.append(ACTIVATIONS[act][0](self.outs[-1] @ W + b))
        return self.outs[-1]

    def backward(self, dY):
        """Backpropagation. dY is dLoss/dOutput, shape (n, n_out). Fills self.grads (same order as self.params)."""
        delta = None
        acts = self._acts()
        # chain rule, going from the last layer back to the first one
        for i in reversed(range(len(self.sizes) - 1)):
            act = acts[i]
            y, a_prev = self.outs[i + 1], self.outs[i]       # this layer's output and its input
            # gradient of the loss for this layer's output: for the last layer that is dY, for the
            # others it is the next layer's delta sent back through the next layer's weights
            d_out = dY if delta is None else delta @ self.params[2 * (i + 1)].T
            # times the activation's derivative gives the gradient before the activation (delta)
            delta = d_out * ACTIVATIONS[act][1](y)
            self.grads[2 * i] = a_prev.T @ delta              # dL/dW = input transposed times delta (summed over the batch)
            self.grads[2 * i + 1] = delta.sum(axis=0)        # dL/db = delta summed over the batch
        return self.grads


def mse(pred, target):
    """Mean squared error and its gradient, returns (loss, dLoss/dpred).

    We use MSE because the targets are continuous angles, and squaring punishes big joint
    errors the most, which are the ones that move a foot the furthest.
    L = mean((pred - target)^2) over all N numbers, so dL/dpred = 2 (pred - target) / N.
    """
    diff = pred - target
    return float(np.mean(diff ** 2)), 2.0 * diff / diff.size


class SGD:
    """Stochastic gradient descent with momentum: v = momentum * v - lr * g, then p = p + v.
    Momentum smooths out the noisy mini-batch gradients and speeds up along directions that
    stay the same from step to step."""

    def __init__(self, lr=0.01, momentum=0.9):
        self.lr, self.momentum, self.v = lr, momentum, None

    def step(self, params, grads):
        """Update every parameter in place."""
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.v):
            v *= self.momentum
            v -= self.lr * g
            p += v


class Adam:
    """Adam optimiser (Kingma and Ba, 2015). It keeps a running average of the gradient (m) and
    of the gradient squared (v) for every weight, so each weight gets its own step size. It is
    much less sensitive to the learning rate than SGD, which our learning rate sweep showed too."""

    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, params, grads):
        """Update every parameter in place (t counts the updates, for the bias correction)."""
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g                           # running average of the gradient
            v *= self.b2
            v += (1 - self.b2) * g * g                       # running average of the gradient squared
            # m and v start at 0 so they are too small at the beginning, dividing by (1 - b^t) fixes that
            m_hat, v_hat = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
            # every weight moves by about lr per step, however big or small its gradient is
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train(model, X, Y, Xval, Yval, optimizer, epochs=1000, batch_size=64, patience=100, seed=0, log_every=0,
          l2=0.0, restore_best=True):
    """Mini-batch training with early stopping on the validation loss.

    l2 > 0 adds weight decay: loss + l2/2 * sum(W^2) over the weight matrices (not the biases),
    which is the same as adding l2 * W to the gradient. It keeps the weights small.
    restore_best=True puts back the weights of the best validation epoch at the end (early stopping).
    restore_best=False keeps the last epoch, for when we train for a fixed number of epochs.
    Returns the history {"train": [...], "val": [...], "best_epoch": k}.
    """
    rng = np.random.default_rng(seed)
    hist = {"train": [], "val": [], "best_epoch": 0}
    best, best_params, wait = np.inf, [p.copy() for p in model.params], 0
    for epoch in range(epochs):
        order = rng.permutation(len(X))                   # shuffle every epoch so the batches are different
        for start in range(0, len(X), batch_size):        # mini-batches: lots of small, noisy updates per epoch
            idx = order[start:start + batch_size]
            _, d = mse(model.forward(X[idx]), Y[idx])     # forward pass and dLoss/dOutput
            grads = model.backward(d)                     # backpropagation
            if l2:                                        # weight decay only on the weights (even indexes), not the biases
                grads = [g + l2 * p if i % 2 == 0 else g for i, (g, p) in enumerate(zip(grads, model.params))]
            optimizer.step(model.params, grads)
        # loss on the whole training and validation sets after every epoch, for the loss curves
        hist["train"].append(mse(model.forward(X), Y)[0])
        hist["val"].append(mse(model.forward(Xval), Yval)[0])
        if log_every and epoch % log_every == 0:
            print(f"epoch {epoch:5d}  train {hist['train'][-1]:.6f}  val {hist['val'][-1]:.6f}", flush=True)
        if hist["val"][-1] < best:                        # remember the best validation epoch so far
            best, best_params, wait, hist["best_epoch"] = hist["val"][-1], [p.copy() for p in model.params], 0, epoch
        else:
            wait += 1
            if wait >= patience:                          # no improvement for `patience` epochs, so we stop
                break
    if restore_best:
        for p, q in zip(model.params, best_params):
            p[...] = q
    return hist


def save(model, path, **extra):
    """Save the weights, layer sizes, activations and any extra values (like the speed normalisation) in one .npz."""
    arrays = {f"p{i}": p for i, p in enumerate(model.params)}
    np.savez(path, sizes=np.array(model.sizes), hidden=model.hidden, output=model.output, **arrays,
             **{f"extra_{k}": np.asarray(v) for k, v in extra.items()})


def load(path):
    """Load a network saved with save(). Returns (model, dict of the extra values)."""
    with np.load(path) as f:
        model = MLP(f["sizes"].tolist(), str(f["hidden"]), str(f["output"]))
        for i in range(len(model.params)):
            model.params[i][...] = f[f"p{i}"]
        extra = {k[6:]: f[k] for k in f.files if k.startswith("extra_")}
    return model, extra


def gradient_check(model, X, Y, eps=1e-6):
    """Compare the backprop gradients with numerical ones, (L(p + eps) - L(p - eps)) / (2 eps), for every weight.
    Returns the biggest relative difference. Below 1e-5 means our backprop is right."""
    _, d = mse(model.forward(X), Y)
    analytic = [g.copy() for g in model.backward(d)]
    worst = 0.0
    for p, g in zip(model.params, analytic):
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = p[i]
            p[i] = old + eps
            up = mse(model.forward(X), Y)[0]
            p[i] = old - eps
            down = mse(model.forward(X), Y)[0]
            p[i] = old
            num = (up - down) / (2 * eps)
            worst = max(worst, abs(num - g[i]) / max(1e-8, abs(num) + abs(g[i])))
    return worst


if __name__ == "__main__":
    import os
    import tempfile

    # 1. backprop gives the same gradients as finite differences, for all the activations
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(8, 3)), rng.uniform(-0.9, 0.9, size=(8, 2))
    for hidden in ("tanh", "relu", "sigmoid"):
        for output in ("tanh", "linear"):
            err = gradient_check(MLP([3, 5, 4, 2], hidden, output, seed=1), X, Y)
            assert err < 1e-5, (hidden, output, err)
    print("gradient check passed for tanh/relu/sigmoid hidden x tanh/linear output")

    # 2. both optimisers can learn a simple smooth function
    t = rng.uniform(0, 2 * np.pi, 400)
    Xs, Ys = np.column_stack([np.sin(t), np.cos(t)]), 0.8 * np.column_stack([np.sin(2 * t), np.cos(3 * t)])
    for opt in (SGD(0.05, 0.9), Adam(0.01)):
        m = MLP([2, 32, 32, 2], "tanh", "tanh", seed=0)
        h = train(m, Xs[:300], Ys[:300], Xs[300:], Ys[300:], opt, epochs=400, batch_size=32, patience=100)
        assert h["val"][h["best_epoch"]] < 0.01 * h["val"][0], (type(opt).__name__, h["val"][0], min(h["val"]))
        print(f"{type(opt).__name__:4s} converged: val loss {h['val'][0]:.4f} -> {min(h['val']):.6f}")

    # 3. weight decay makes the weights smaller
    norms = []
    for l2 in (0.0, 1e-2):
        m_l2 = MLP([2, 32, 32, 2], "tanh", "tanh", seed=0)
        train(m_l2, Xs[:300], Ys[:300], Xs[300:], Ys[300:], Adam(0.01), epochs=100, patience=100, l2=l2)
        norms.append(sum(float((w ** 2).sum()) for w in m_l2.params[0::2]))
    assert norms[1] < norms[0], norms
    print(f"weight decay shrinks the weights: sum W^2 {norms[0]:.1f} -> {norms[1]:.1f}")

    # 4. saving and loading gives back the same network
    path = os.path.join(tempfile.mkdtemp(), "m.npz")
    save(m, path, mean=np.arange(3.0))
    m2, extra = load(path)
    assert np.allclose(m2.forward(Xs), m.forward(Xs)) and np.allclose(extra["mean"], np.arange(3.0))
    print("save/load round trip passed\nnn self-check passed")
