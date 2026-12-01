"""Figures for the speed network. Run after train_speed:

    cd "Group 8 - Course Work"
    python -m part2_nn.nn_plots          # -> outputs/nn_speed/*.png

    loss_curves.png        training loss of the final model + validation loss of its 3 folds
    lr_sweep.png           leave-one-speed-out error vs learning rate, Adam and SGD + momentum, with the blend
                           scored on the same validation speeds
    experiments.png        error of every configuration: choosing score and held-out test speed, with the blend
                           on each (validation speeds and test speed)
    predicted_vs_target.png  joint angles over the cycle on the held-out speed: GA target, network,
                           and the no-learning baseline (blend of the neighbouring gaits)
    poses.png              3D poses at 4 points of the cycle: GA target vs network
    joint_speeds.txt       peak joint speed (rad/s) of every GA gait and of the network's gait at the same speed
    baseline.txt           network vs blend, speed by speed: the 3 validation speeds and the test speed
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from part2_nn.kinematics import MOTOR_NAMES, plot_pose
from part2_nn.predict import gait_for_speed
from part2_nn.speed_data import FOLDS, HELD_OUT, RUNS, blend, load_frames
from part2_nn.train_speed import OUT
from part2_nn.webots import GA_PERIOD_S


def _save(fig, name):
    """Write a figure to outputs/nn_speed/<name>, close it -> its path."""
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def loss_curves(res):
    """Training progress: the final model's training loss and each fold's validation loss on its hidden speed."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    final = res["final"]
    ax.semilogy(final["train"], lw=2,
                label=f"final model: training loss ({final['epochs']} epochs, all {len(RUNS) - 1} training speeds)")
    for f in final["loso"]["folds"]:
        ax.semilogy(f["val"], lw=1, alpha=0.8, label=f"fold: validation loss on hidden {f['val_run']}")
        ax.axvline(f["best_epoch"], color="grey", lw=0.5, ls=":")
    ax.set(xlabel="Epoch", ylabel="MSE (scaled angles)", title="Training progress (dotted: early-stopping epochs)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    return _save(fig, "loss_curves.png")


def fold_baseline():
    """The blend scored the way the network's settings are chosen: on each validation speed, mixing only that
    fold's training gaits (never the test gait) -> mean RMSE (deg) over the folds, comparable to the curves."""
    return float(np.mean([np.degrees(np.sqrt(np.mean((blend(f, exclude=(HELD_OUT,)) - load_frames(f)) ** 2)))
                          for f in FOLDS]))


def lr_sweep(res):
    """Leave-one-speed-out error against learning rate, for Adam and SGD with momentum, with the blend baseline
    scored on the same validation speeds."""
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
    """Every experiment's leave-one-speed-out error (which chose the settings) next to its test error (reported)."""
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
    """The held-out GA gait against the network's gait for the same speed, and the blend baseline, for 6 joints."""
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
    """3D spider poses at 4 points of the cycle: the held-out GA gait (top) and the network's (bottom)."""
    target, pred = load_frames(HELD_OUT), gait_for_speed(RUNS[HELD_OUT])
    fig = plt.figure(figsize=(16, 8))
    for i, k in enumerate((0, 75, 150, 225)):
        plot_pose(fig.add_subplot(2, 4, i + 1, projection="3d"), target[k], f"GA target, frame {k}")
        plot_pose(fig.add_subplot(2, 4, i + 5, projection="3d"), pred[k], f"network, frame {k}")
    fig.suptitle(f"Held-out speed {RUNS[HELD_OUT]:.3f} m/cycle: GA gait (top) vs network output (bottom)")
    return _save(fig, "poses.png")


def joint_speeds():
    """Peak joint speed of each GA gait and of the network's gait for the same speed, played at the GA's
    4.8 s per cycle (largest change between neighbouring frames, the loop seam included) -> joint_speeds.txt."""
    def peak(frames):
        return np.abs(np.roll(frames, -1, axis=0) - frames).max() * len(frames) / GA_PERIOD_S
    lines = ["peak joint speed (rad/s) at the GA's pace; the motors allow 2.0, our cap is 1.9",
             f"{'GA gait':14s} {'m/cycle':>8s} {'GA':>6s} {'network':>8s}"]
    for run in sorted(RUNS, key=RUNS.get):
        lines.append(f"{run:14s} {RUNS[run]:8.3f} {peak(load_frames(run)):6.2f} {peak(gait_for_speed(RUNS[run])):8.2f}")
    path = os.path.join(OUT, "joint_speeds.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def baseline_table(res):
    """The final configuration against the blend on each validation speed (the network's fold model; the blend from
    that fold's training gaits only) and on the test speed (final model; blend of the test gait's neighbours)."""
    def blend_err(run, exclude):
        return np.degrees(np.sqrt(np.mean((blend(run, exclude=exclude) - load_frames(run)) ** 2)))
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
