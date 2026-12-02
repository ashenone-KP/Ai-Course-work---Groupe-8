"""Trains the speed network and picks its settings.

Every setting we try (learning rate, optimiser, activation, network size, batch size and L2)
is scored with leave-one-speed-out validation on the 3 validation gaits. The smallest network
within 2% of the best score is then trained again on all the training gaits and saved.
The test gait is only used to report the error at the end, never to choose anything.

Run  python -m part2_nn.train_speed           (about 20 minutes, replaces the saved model)
     python -m part2_nn.train_speed --quick   (short run to check it all works, saves *_quick files)
"""
import os

# we train lots of networks at the same time in separate processes, so each process should
# only use one thread for numpy, otherwise they all fight over the CPU and it gets much slower.
# This has to be set before numpy is imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from part2_nn import nn
from part2_nn.speed_data import FOLDS, HELD_OUT, ROOT, RUNS, blend, build, load_frames, scale, unscale

# the starting settings, every experiment below changes one thing from these
BASE = {"sizes": [64, 64], "hidden": "tanh", "opt": "adam", "lr": 1e-3, "batch": 64,
        "l2": 0.0, "epochs": 3000, "patience": 300, "seed": 0}
# What we found (see outputs/nn_speed/summary.txt):
# - Adam worked for every learning rate from 0.0003 to 0.01. SGD with momentum needed a much
#   bigger learning rate and was still improving when it reached 3000 epochs.
# - tanh was a lot better than relu, probably because the joint angles are smooth curves.
# - All the network sizes were close, so the tie rule below picks the small 16x16 network.
# - Every L2 value made it worse. The training error is tiny (MSE around 1e-5) so even
#   l2 = 1e-4 gives a penalty much bigger than the error and pulls the weights too far.
#   Early stopping on the validation gait already stops the network from overfitting.
EXPERIMENTS = {
    "learning rate (Adam)": [{"lr": x} for x in (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)],
    "learning rate (SGD + momentum 0.9)": [{"opt": "sgd", "lr": x} for x in (3e-3, 1e-2, 3e-2, 1e-1, 3e-1)],
    "hidden activation": [{"hidden": a} for a in ("tanh", "relu", "sigmoid")],
    "architecture": [{"sizes": s} for s in ([16, 16], [32, 32], [64, 64], [128, 128], [64], [64, 64, 64])],
    "batch size": [{"batch": b} for b in (16, 64, 256)],
    "weight decay (L2)": [{"l2": x} for x in (0.0, 1e-4, 1e-3, 1e-2)],
}
# how each run is named in the tables and plots
LABEL = {"learning rate (Adam)": lambda c: f"lr {c['lr']:g}",
         "learning rate (SGD + momentum 0.9)": lambda c: f"lr {c['lr']:g}",
         "hidden activation": lambda c: c["hidden"],
         "architecture": lambda c: "x".join(map(str, c["sizes"])),
         "batch size": lambda c: f"batch {c['batch']}",
         "weight decay (L2)": lambda c: f"l2 {c['l2']:g}"}

OUT = os.path.join(ROOT, "outputs", "nn_speed")
MODEL_PATH = os.path.join(ROOT, "part2_nn", "models", "speed_model.npz")
# scores within 2% of the best one count as a tie. With one seed and 3 folds a smaller
# difference is probably just noise, and then we would rather have the smaller network
TIE = 0.02


def n_weights(cfg):
    """Number of weights and biases in the network."""
    sizes = [3, *cfg["sizes"], 24]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def make_model(cfg):
    """A new network and optimiser for these settings. The output layer is tanh because
    the targets are scaled to fit inside -1..1."""
    model = nn.MLP([3, *cfg["sizes"], 24], cfg["hidden"], "tanh", seed=cfg["seed"])
    opt = nn.Adam(cfg["lr"]) if cfg["opt"] == "adam" else nn.SGD(cfg["lr"], momentum=0.9)
    return model, opt


def rmse_deg(pred_scaled, target_scaled):
    """Root mean square joint angle error in degrees, after undoing the scaling. This is the score we use everywhere."""
    return float(np.degrees(np.sqrt(np.mean((unscale(pred_scaled) - unscale(target_scaled)) ** 2))))


def mae_deg(pred_scaled, target_scaled):
    """Mean absolute joint angle error in degrees (a few big errors affect it less than the RMSE)."""
    return float(np.degrees(np.mean(np.abs(unscale(pred_scaled) - unscale(target_scaled)))))


def fit(cfg, data, epochs=None, early_stop=True):
    """Train one network on data["X_train"] with early stopping on data["X_val"]. Returns (model, history, seconds)."""
    model, opt = make_model(cfg)
    t0 = time.perf_counter()
    hist = nn.train(model, data["X_train"], data["Y_train"], data["X_val"], data["Y_val"], opt,
                    epochs=epochs or cfg["epochs"], batch_size=cfg["batch"],
                    patience=cfg["patience"] if early_stop else 10 ** 9, seed=cfg["seed"], l2=cfg["l2"],
                    restore_best=early_stop)      # without early stopping we keep the last epoch's weights
    return model, hist, time.perf_counter() - t0


def run_config(cfg):
    """Leave-one-speed-out for one set of settings: one network for each validation gait.
    The fold models' error on the test gait is saved too, but only to report it, never to choose."""
    folds = []
    for val_run in FOLDS:
        data = build(val_run=val_run)
        model, hist, secs = fit(cfg, data)
        folds.append({"val_run": val_run, "train": hist["train"], "val": hist["val"],
                      "best_epoch": hist["best_epoch"], "val_rmse_deg": rmse_deg(model.forward(data["X_val"]), data["Y_val"]),
                      "test_rmse_deg": rmse_deg(model.forward(data["X_test"]), data["Y_test"]), "seconds": secs})
    return {"config": cfg, "folds": folds,
            "cv_rmse_deg": float(np.mean([f["val_rmse_deg"] for f in folds])),
            "test_rmse_deg": float(np.mean([f["test_rmse_deg"] for f in folds])),
            "best_epoch": int(np.mean([f["best_epoch"] for f in folds])),
            "seconds": float(sum(f["seconds"] for f in folds))}


def baseline():
    """Error of the no-learning baseline (blend of the two neighbouring gaits) on the test gait."""
    guess, target = scale(blend(HELD_OUT)), scale(load_frames(HELD_OUT))
    return rmse_deg(guess, target), mae_deg(guess, target)


def main(argv=None):
    """Run all the experiments, train the chosen settings again on everything and save the results."""
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="300 epochs per run")
    args = p.parse_args(argv)
    base = dict(BASE, **({"epochs": 300, "patience": 100} if args.quick else {}))
    out, model_path = OUT, MODEL_PATH
    if args.quick:                               # a quick test run should never overwrite the real model
        out, model_path = OUT + "_quick", MODEL_PATH.replace(".npz", "_quick.npz")
    os.makedirs(out, exist_ok=True)

    jobs = [(name, dict(base, **change)) for name, changes in EXPERIMENTS.items() for change in changes]
    # the base settings appear in several experiments, so we only train each different config once
    distinct = list({json.dumps(cfg, sort_keys=True): cfg for _, cfg in jobs}.values())
    print(f"training {len(distinct)} configurations x {len(FOLDS)} folds in parallel...", flush=True)
    with ProcessPoolExecutor() as pool:
        done = dict(zip((json.dumps(c, sort_keys=True) for c in distinct), pool.map(run_config, distinct)))
    results, by_exp = [], {}
    for name, cfg in jobs:
        r = dict(done[json.dumps(cfg, sort_keys=True)], label=LABEL[name](cfg))
        results.append(r)
        by_exp.setdefault(name, []).append(r)

    b_rmse, b_mae = baseline()
    lines = [f"baseline (blend of the neighbouring gaits): test RMSE {b_rmse:.2f} deg, mean abs {b_mae:.2f} deg",
             "per configuration: leave-one-speed-out RMSE (used to choose) | test-speed RMSE (reported only)"]
    for name, runs in by_exp.items():
        lines.append(f"\n{name}")
        for r in runs:
            lines.append(f"  {r['label']:10s} LOSO {r['cv_rmse_deg']:5.2f} deg | test {r['test_rmse_deg']:5.2f} deg"
                         f"  best epoch ~{r['best_epoch']:5d}  {r['seconds']:6.1f} s")
    print("\n".join(lines), flush=True)

    # Choosing the final model: every config within TIE of the lowest leave-one-speed-out error
    # counts, and we keep the one with the fewest weights. It is then trained again on every
    # frame of all the non-test gaits, for the average best epoch of its folds (+1 because
    # best_epoch counts from 0)
    best = min(r["cv_rmse_deg"] for r in results)
    tied = [r for r in results if r["cv_rmse_deg"] <= best * (1 + TIE)]
    sel = min(tied, key=lambda r: (n_weights(r["config"]), r["cv_rmse_deg"]))
    lines.append(f"\nchoice: lowest leave-one-speed-out error {best:.4f} deg; within {TIE:.0%} of it: "
                 + ", ".join(f"{r['label']} {r['cv_rmse_deg']:.4f} deg ({n_weights(r['config'])} weights)" for r in tied)
                 + "; the smallest is kept")
    print(lines[-1], flush=True)
    final = sel["config"]
    epochs = sel["best_epoch"] + 1
    data = build()
    model, hist, secs = fit(final, data, epochs=epochs, early_stop=False)
    test_rmse, test_mae = rmse_deg(model.forward(data["X_test"]), data["Y_test"]), mae_deg(model.forward(data["X_test"]), data["Y_test"])
    lines.append(f"\nfinal {final}\n  LOSO {sel['cv_rmse_deg']:.2f} deg; trained {epochs} epochs on all {len(data['X_train'])} "
                 f"frames of the {len(RUNS) - 1} non-test speeds; test-speed RMSE {test_rmse:.2f} deg, mean abs {test_mae:.2f} deg ({secs:.1f} s)")
    print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    train_speeds = [RUNS[r] for r in data["train_runs"]]
    # the speed normalisation and the range of training speeds are saved with the weights,
    # predict.py needs them to build the inputs and to warn when a speed is outside the range
    nn.save(model, model_path, speed_mean=data["speed_mean"], speed_std=data["speed_std"],
            train_runs=np.array(data["train_runs"]), held_out=HELD_OUT,
            speed_min=min(train_speeds), speed_max=max(train_speeds))

    with open(os.path.join(out, "experiments.json"), "w") as f:
        json.dump({"base": base, "folds": FOLDS, "experiments": by_exp, "baseline_rmse_deg": b_rmse,
                   "baseline_mae_deg": b_mae, "final": {"config": final, "epochs": epochs, "loso": sel,
                                                         "train": hist["train"], "test_rmse_deg": test_rmse,
                                                         "test_mae_deg": test_mae}}, f)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {model_path} and {out}", flush=True)


if __name__ == "__main__":
    main()
