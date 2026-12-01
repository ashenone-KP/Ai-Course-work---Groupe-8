"""Train the speed-conditioned gait network and run the hyperparameter experiments.

    cd "Group 8 - Course Work"
    python -m part2_nn.train_speed            # every experiment (parallel) + the final model
    python -m part2_nn.train_speed --quick    # 300 epochs per run, to check the pipeline

Model selection is leave-one-speed-out. Each configuration is trained 3 times; each time one inner
training speed (FOLDS) is hidden and used as the validation set, both for early stopping and to
score the configuration (mean joint-angle RMSE in degrees on the hidden speed). The real test
speed (HELD_OUT, the median speed) is never used for any choice; its error is only reported.
FOLDS and HELD_OUT are chosen from whatever GA gaits are in data/ga_gaits/ (speed_data.choose_splits).
Why: validating on random frames of the training gaits (first attempt) rewarded the models that
memorised the training speeds best, and those were the worst on a new speed.

Each experiment changes one setting of BASE. The final model is the smallest network (fewest weights) among
the configurations within TIE (2%) of the lowest leave-one-speed-out error: with one seed and 3 folds,
smaller differences are noise, and the simpler model is the safer choice (combining each experiment's best
setting was tried first: 128x128 + lr 0.03 + batch 16 together diverged, best epoch ~3, though each helped alone).
It is retrained on all non-test speeds for its folds' mean best epoch and saved to
part2_nn/models/speed_model.npz with its input normalisation.
Results in outputs/nn_speed/: experiments.json (all histories, for plots) and summary.txt.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # many worker processes: one maths-library thread each, or they fight

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from part2_nn import nn
from part2_nn.speed_data import DATASET_ID, FOLDS, HELD_OUT, ROOT, RUNS, blend, build, load_frames, scale, unscale

BASE = {"sizes": [64, 64], "hidden": "tanh", "opt": "adam", "lr": 1e-3, "batch": 64,
        "l2": 0.0, "epochs": 3000, "patience": 300, "seed": 0}
EXPERIMENTS = {
    "learning rate (Adam)": [{"lr": x} for x in (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)],
    "learning rate (SGD + momentum 0.9)": [{"opt": "sgd", "lr": x} for x in (3e-3, 1e-2, 3e-2, 1e-1, 3e-1)],
    "hidden activation": [{"hidden": a} for a in ("tanh", "relu", "sigmoid")],
    "architecture": [{"sizes": s} for s in ([16, 16], [32, 32], [64, 64], [128, 128], [64], [64, 64, 64])],
    "batch size": [{"batch": b} for b in (16, 64, 256)],
    "weight decay (L2)": [{"l2": x} for x in (0.0, 1e-4, 1e-3, 1e-2)],
}
LABEL = {"learning rate (Adam)": lambda c: f"lr {c['lr']:g}",
         "learning rate (SGD + momentum 0.9)": lambda c: f"lr {c['lr']:g}",
         "hidden activation": lambda c: c["hidden"],
         "architecture": lambda c: "x".join(map(str, c["sizes"])),
         "batch size": lambda c: f"batch {c['batch']}",
         "weight decay (L2)": lambda c: f"l2 {c['l2']:g}"}

OUT = os.path.join(ROOT, "outputs", "nn_speed")
MODEL_PATH = os.path.join(ROOT, "part2_nn", "models", "speed_model.npz")
TIE = 0.02          # leave-one-speed-out errors within 2% of the best count as tied (one seed, 3 folds)


def n_weights(cfg):
    """Number of weights and biases of a 3 -> hidden -> 24 network."""
    sizes = [3, *cfg["sizes"], 24]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def make_model(cfg):
    """A fresh 3 -> hidden -> 24 network (tanh output: angles scaled to the motor limits) and its optimiser."""
    model = nn.MLP([3, *cfg["sizes"], 24], cfg["hidden"], "tanh", seed=cfg["seed"])
    opt = nn.Adam(cfg["lr"]) if cfg["opt"] == "adam" else nn.SGD(cfg["lr"], momentum=0.9)
    return model, opt


def rmse_deg(pred_scaled, target_scaled):
    """Root-mean-square joint-angle error in degrees, after undoing the scaling (the score reported throughout)."""
    return float(np.degrees(np.sqrt(np.mean((unscale(pred_scaled) - unscale(target_scaled)) ** 2))))


def mae_deg(pred_scaled, target_scaled):
    """Mean absolute joint-angle error in degrees (less sensitive to a few large errors than the RMSE)."""
    return float(np.degrees(np.mean(np.abs(unscale(pred_scaled) - unscale(target_scaled)))))


def fit(cfg, data, epochs=None, early_stop=True):
    """Train one network on data["X_train"] with early stopping on data["X_val"] -> (model, history, seconds)."""
    model, opt = make_model(cfg)
    t0 = time.perf_counter()
    hist = nn.train(model, data["X_train"], data["Y_train"], data["X_val"], data["Y_val"], opt,
                    epochs=epochs or cfg["epochs"], batch_size=cfg["batch"],
                    patience=cfg["patience"] if early_stop else 10 ** 9, seed=cfg["seed"], l2=cfg["l2"],
                    restore_best=early_stop)      # no early stopping: keep the last epoch's weights
    return model, hist, time.perf_counter() - t0


def run_config(cfg):
    """Leave-one-speed-out: one fit per fold. Returns the fold scores and histories, plus the
    held-out test error of the fold models (reported only, never used to choose)."""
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
    """No-learning baseline for the test speed: blend the two neighbouring gaits linearly by speed."""
    guess, target = scale(blend(HELD_OUT)), scale(load_frames(HELD_OUT))
    return rmse_deg(guess, target), mae_deg(guess, target)


def main(argv=None):
    """Every experiment x every fold in parallel, pick the smallest network within TIE of the lowest
    leave-one-speed-out error, retrain it on all non-test speeds, report the test speed and the blend
    baseline, save everything."""
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="300 epochs per run")
    args = p.parse_args(argv)
    base = dict(BASE, **({"epochs": 300, "patience": 100} if args.quick else {}))
    out, model_path = OUT, MODEL_PATH
    if args.quick:                               # a pipeline check must never replace the real model or results
        out, model_path = OUT + "_quick", MODEL_PATH.replace(".npz", "_quick.npz")
    os.makedirs(out, exist_ok=True)

    jobs = [(name, dict(base, **change)) for name, changes in EXPERIMENTS.items() for change in changes]
    # the base configuration appears in several experiments: train each distinct configuration once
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

    # final: the smallest network among the configurations tied (within TIE) with the lowest leave-one-speed-out
    # error, retrained on every frame of every non-test speed for its folds' mean number of epochs
    # (best_epoch counts from 0, hence +1)
    best = min(r["cv_rmse_deg"] for r in results)
    tied = [r for r in results if r["cv_rmse_deg"] <= best * (1 + TIE)]
    sel = min(tied, key=lambda r: (n_weights(r["config"]), r["cv_rmse_deg"]))
    lines.append(f"\nchoice: lowest leave-one-speed-out error {best:.4f} deg; within {TIE:.0%} of it: "
                 + ", ".join(f"{r['label']} {r['cv_rmse_deg']:.4f} deg ({n_weights(r['config'])} weights)" for r in tied)
                 + "; the smallest is kept")
    print(lines[-1], flush=True)
    final = sel["config"]
    epochs = sel["best_epoch"] + 1
    data = build(val_frac=0)
    model, hist, secs = fit(final, data, epochs=epochs, early_stop=False)
    test_rmse, test_mae = rmse_deg(model.forward(data["X_test"]), data["Y_test"]), mae_deg(model.forward(data["X_test"]), data["Y_test"])
    lines.append(f"\nfinal {final}\n  LOSO {sel['cv_rmse_deg']:.2f} deg; trained {epochs} epochs on all {len(data['X_train'])} "
                 f"frames of the {len(RUNS) - 1} non-test speeds; test-speed RMSE {test_rmse:.2f} deg, mean abs {test_mae:.2f} deg ({secs:.1f} s)")
    print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    train_speeds = [RUNS[r] for r in data["train_runs"]]
    # the model remembers what it was trained on, so predict/benchmark can tell when the gaits have changed
    nn.save(model, model_path, speed_mean=data["speed_mean"], speed_std=data["speed_std"],
            train_runs=np.array(data["train_runs"]), held_out=HELD_OUT,
            speed_min=min(train_speeds), speed_max=max(train_speeds), dataset=DATASET_ID)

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
