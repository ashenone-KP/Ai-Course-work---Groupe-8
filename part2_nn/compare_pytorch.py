"""Checks our numpy network against PyTorch.

Both networks start from the same weights and get the same batches, so if our backprop
and optimiser are right they should end up almost exactly the same. It uses the settings
of the final model from experiments.json.

Run  python -m part2_nn.compare_pytorch   (needs torch installed)
Writes outputs/nn_speed/pytorch_comparison.txt and pytorch_comparison.png.
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from part2_nn import nn
from part2_nn.speed_data import build
from part2_nn.train_speed import OUT, make_model, rmse_deg

ACT = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU, "sigmoid": torch.nn.Sigmoid, "linear": torch.nn.Identity}


def torch_copy(model):
    """Make a torch network with the same layers, activations and weights as our numpy one (float64)."""
    layers = []
    for i, act in enumerate(model._acts()):
        W, b = model.params[2 * i], model.params[2 * i + 1]
        lin = torch.nn.Linear(W.shape[0], W.shape[1]).double()
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(W.T.copy()))      # torch stores weights as (out, in), we use (in, out)
            lin.bias.copy_(torch.from_numpy(b.copy()))
        layers += [lin, ACT[act]()]
    return torch.nn.Sequential(*layers)


def torch_optimizer(cfg, params):
    """Torch's Adam or SGD with the same settings as ours."""
    if cfg["opt"] == "adam":
        return torch.optim.Adam(params, lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-8)
    return torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9)


def gradient_agreement(cfg, d):
    """Biggest difference between our backprop gradients and torch's autograd, on one batch with the same weights."""
    ours, _ = make_model(cfg)
    net = torch_copy(ours)
    X, Y = d["X_train"][:64], d["Y_train"][:64]
    _, dpred = nn.mse(ours.forward(X), Y)
    g_ours = ours.backward(dpred)
    loss = torch.nn.functional.mse_loss(net(torch.from_numpy(X)), torch.from_numpy(Y))
    loss.backward()
    g_torch = []
    for m in net:
        if isinstance(m, torch.nn.Linear):
            g_torch += [m.weight.grad.numpy().T, m.bias.grad.numpy()]
    return max(float(np.abs(a - b).max()) for a, b in zip(g_ours, g_torch))


def train_torch(cfg, d, epochs, net):
    """The same training loop as nn.train but in torch. Returns the training loss after every epoch."""
    opt = torch_optimizer(cfg, net.parameters())
    rng = np.random.default_rng(cfg["seed"])                    # same seed so we get the same batches as nn.train
    X, Y = torch.from_numpy(d["X_train"]), torch.from_numpy(d["Y_train"])
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(X), cfg["batch"]):
            idx = torch.from_numpy(order[start:start + cfg["batch"]])
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(X[idx]), Y[idx])
            if cfg["l2"]:                                           # same weight decay as nn.train
                loss = loss + cfg["l2"] / 2 * sum((m.weight ** 2).sum() for m in net if isinstance(m, torch.nn.Linear))
            loss.backward()
            opt.step()
        with torch.no_grad():
            losses.append(float(torch.nn.functional.mse_loss(net(X), Y)))
    return losses


def main():
    """Compare the gradients, then train both networks from the same start and save the results."""
    with open(os.path.join(OUT, "experiments.json")) as f:
        final = json.load(f)["final"]
    cfg, epochs = final["config"], final["epochs"]
    torch.set_num_threads(1)               # the times are only a rough guide, numpy's threads aren't controlled here
    d = build()                            # same data as the final model

    grad_diff = gradient_agreement(cfg, d)

    ours, opt = make_model(cfg)
    net = torch_copy(ours)                 # same starting weights
    t0 = time.perf_counter()
    # restore_best=False so both keep their last epoch's weights and the two can be compared directly
    hist = nn.train(ours, d["X_train"], d["Y_train"], d["X_val"], d["Y_val"], opt, epochs=epochs,
                    batch_size=cfg["batch"], patience=10 ** 9, seed=cfg["seed"], l2=cfg["l2"], restore_best=False)
    t_ours = time.perf_counter() - t0
    t0 = time.perf_counter()
    torch_losses = train_torch(cfg, d, epochs, net)
    t_torch = time.perf_counter() - t0
    with torch.no_grad():
        pred_torch = net(torch.from_numpy(d["X_test"])).numpy()
    rmse_ours, rmse_torch = rmse_deg(ours.forward(d["X_test"]), d["Y_test"]), rmse_deg(pred_torch, d["Y_test"])
    weight_diff = max(float(np.abs(W - m.weight.detach().numpy().T).max())
                      for W, m in zip(ours.params[0::2], [m for m in net if isinstance(m, torch.nn.Linear)]))

    text = (f"config {cfg}, {epochs} epochs, float64, same initial weights and batches\n"
            f"gradient agreement on one batch: max |numpy - torch autograd| = {grad_diff:.2e}\n"
            f"final training loss: numpy {hist['train'][-1]:.6e}  torch {torch_losses[-1]:.6e}\n"
            f"largest weight difference after training: {weight_diff:.2e}\n"
            f"held-out test speed RMSE: numpy {rmse_ours:.3f} deg  torch {rmse_torch:.3f} deg\n"
            f"training time: numpy {t_ours:.1f} s  torch {t_torch:.1f} s (1 thread)\n")
    print(text, flush=True)
    with open(os.path.join(OUT, "pytorch_comparison.txt"), "w") as f:
        f.write(text)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(hist["train"], lw=3, alpha=0.6, label=f"numpy, from scratch ({t_ours:.1f} s)")
    ax.semilogy(torch_losses, "k--", lw=1, label=f"PyTorch ({t_torch:.1f} s)")
    ax.set(xlabel="Epoch", ylabel="Training MSE", title="Same network, same start, same batches: numpy vs PyTorch")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.savefig(os.path.join(OUT, "pytorch_comparison.png"), dpi=120, bbox_inches="tight")
    print(os.path.join(OUT, "pytorch_comparison.png"))


if __name__ == "__main__":
    main()
