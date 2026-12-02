"""Draws the figures and tables for Part 2 from the saved network and the training results.

Run  python -m part2_nn.nn_plots   (writes everything to outputs/nn_speed/)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from part2_nn.kinematics import MOTOR_NAMES, plot_pose
from part2_nn.predict import gait_for_speed, peak_joint_speed
from part2_nn.speed_data import FOLDS, HELD_OUT, RUNS, blend, load_frames
from part2_nn.train_speed import OUT


def _save(fig, name):
    """Save a figure in outputs/nn_speed/ and close it. Returns the path."""
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def loss_curves(res):
    """Training loss of the final model, and the validation loss of each fold on its hidden speed."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    final = res["final"]
    ax.semilogy(final["train"], lw=2,
                label=f"final model: training loss ({final['epochs']} epochs, all {len(RUNS) - 1} training speeds)")
    for f in final["loso"]["folds"]:
        ax.semilogy(f["val"], lw=1, alpha=0.8, label=f"fold: validation loss on hidden {f['val_run']}")
        ax.axvline(f["best_epoch"], color="grey", lw=0.5, ls=":")      # where early stopping picked the weights
    ax.set(xlabel="Epoch", ylabel="MSE (scaled angles)", title="Training progress (dotted: early-stopping epochs)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    return _save(fig, "loss_curves.png")


def blend_err(run, exclude=()):
    """RMSE in degrees of the blend baseline for a gait, compared with the real GA gait."""
    return float(np.degrees(np.sqrt(np.mean((blend(run, exclude=exclude) - load_frames(run)) ** 2))))


def fold_baseline():
    """Mean blend error on the 3 validation gaits (the test gait is not allowed in the blend, like in training)."""
    return float(np.mean([blend_err(f, (HELD_OUT,)) for f in FOLDS]))


def lr_sweep(res):
    """Validation error against learning rate for Adam and SGD, with the blend as a reference line."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, style in (("learning rate (Adam)", "o-"), ("learning rate (SGD + momentum 0.9)", "s--")):
        runs = res["experiments"][name]
        ax.semilogx([r["config"]["lr"] for r in runs], [r["cv_rmse_deg"] for r in runs], style, label=name)
    ax.axhline(fold_baseline(), color="k", ls=":", label="blend of neighbours, same validation speeds")
    ax.set(xlabel="Learning rate", ylabel="Leave-one-speed-out RMSE (deg)", title="Learning-rate sweep")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    return _save(fig, "lr_sweep.png")


def experiments(res):
    """One bar chart per experiment: validation error (used to choose) next to the test error (only reported)."""
    names = list(res["experiments"])
    fold_blend = fold_baseline()
    fig, axes = plt.subplots(len(names), 1, figsize=(8, 2.3 * len(names)))
    for ax, name in zip(axes, names):
        runs = res["experiments"][name]
        x = np.arange(len(runs))
        ax.bar(x - 0.2, [r["cv_rmse_deg"] for r in runs], 0.4, label="leave-one-speed-out (chooses)")
        ax.bar(x + 0.2, [r["test_rmse_deg"] for r in runs], 0.4, label="held-out test speed (reported)")
        ax.axhline(fold_blend, color="tab:blue", ls=":", lw=1, label="blend, validation speeds")
        ax.axhline(res["baseline_rmse_deg"], color="tab:orange", ls=":", lw=1, label="blend, test speed")
        ax.set_xticks(x, [r["label"] for r in runs], fontsize=8)
        ax.set(title=name, ylabel="RMSE (deg)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, "experiments.png")


def predicted_vs_target():
    """6 joints of the test gait: the GA gait, the network's gait for the same speed and the blend."""
    target = load_frames(HELD_OUT)
    pred = gait_for_speed(RUNS[HELD_OUT])
    baseline = blend(HELD_OUT)
    joints = ["L1_hip_joint", "L1_thigh_joint", "L1_knee_joint", "L4_hip_joint", "L4_thigh_joint", "L4_knee_joint"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    for ax, j in zip(axes.flat, joints):
        k = MOTOR_NAMES.index(j)
        ax.plot(np.degrees(target[:, k]), "k", lw=2, label="GA gait (target)")
        ax.plot(np.degrees(pred[:, k]), "tab:red", lw=1.5, label="network")
        ax.plot(np.degrees(baseline[:, k]), "tab:blue", lw=1, ls="--", label="baseline blend")
        ax.set(title=j.replace("_joint", ""), ylabel="deg")
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Frame")
    axes[0, 0].legend(fontsize=8)
    err = np.degrees(np.sqrt(np.mean((pred - target) ** 2)))
    fig.suptitle(f"Held-out speed {RUNS[HELD_OUT]:.3f} m/cycle (never seen in training): network RMSE {err:.2f} deg")
    fig.tight_layout()
    return _save(fig, "predicted_vs_target.png")


def poses():
    """3D poses at 4 points in the cycle: the GA's test gait on top and the network's gait below."""
    target, pred = load_frames(HELD_OUT), gait_for_speed(RUNS[HELD_OUT])
    fig = plt.figure(figsize=(16, 8))
    for i, k in enumerate((0, 75, 150, 225)):
        plot_pose(fig.add_subplot(2, 4, i + 1, projection="3d"), target[k], f"GA target, frame {k}")
        plot_pose(fig.add_subplot(2, 4, i + 5, projection="3d"), pred[k], f"network, frame {k}")
    fig.suptitle(f"Held-out speed {RUNS[HELD_OUT]:.3f} m/cycle: GA gait (top) vs network output (bottom)")
    return _save(fig, "poses.png")


def joint_speeds():
    """Table of the fastest joint movement for the GA gaits and the network's gaits at the same speeds."""
    lines = ["peak joint speed (rad/s) at the GA's pace; the motors allow 2.0, our cap is 1.9",
             f"{'GA gait':14s} {'m/cycle':>8s} {'GA':>6s} {'network':>8s}"]
    for run in sorted(RUNS, key=RUNS.get):
        ga, net = peak_joint_speed(load_frames(run)), peak_joint_speed(gait_for_speed(RUNS[run]))
        lines.append(f"{run:14s} {RUNS[run]:8.3f} {ga:6.2f} {net:8.2f}")
    path = os.path.join(OUT, "joint_speeds.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def baseline_table(res):
    """Table of the final network's error against the blend, on the validation gaits and the test gait."""
    lines = [f"{'speed':16s} {'network':>8s} {'blend':>8s}  (RMSE, deg)"]
    for f in res["final"]["loso"]["folds"]:
        lines.append(f"{f['val_run'] + ' (val)':16s} {f['val_rmse_deg']:8.3f} {blend_err(f['val_run'], (HELD_OUT,)):8.3f}")
    lines.append(f"{'mean of the 3':16s} {res['final']['loso']['cv_rmse_deg']:8.3f} {fold_baseline():8.3f}")
    lines.append(f"{HELD_OUT + ' (test)':16s} {res['final']['test_rmse_deg']:8.3f} {res['baseline_rmse_deg']:8.3f}")
    path = os.path.join(OUT, "baseline.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    with open(os.path.join(OUT, "experiments.json")) as f:
        res = json.load(f)
    for p in (loss_curves(res), lr_sweep(res), experiments(res), predicted_vs_target(), poses(), joint_speeds(),
              baseline_table(res)):
        print(p)
