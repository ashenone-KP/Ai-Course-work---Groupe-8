"""Builds the training data for the speed network from the GA gaits.

Every frame of a gait is one training sample:
  input  = sin and cos of the phase in the cycle, and the walking speed (normalised)
  output = the 24 joint angles, scaled with each motor's limits so they fit tanh

Run  python -m part2_nn.speed_data  to check the data is built correctly.
"""
import json
import os

import numpy as np

from part2_nn.kinematics import FRAMES, MOTOR_HI, MOTOR_LO
from part2_nn.measure_speeds import GA_DIR, ROOT, SPEEDS

# measured speed (metres per cycle) of each GA gait, written by measure_speeds.py
with open(SPEEDS) as f:
    RUNS = json.load(f)["speeds"]

# The test gait is never used for training or for choosing the settings. We took the
# middle speed so the test checks the network in between speeds it has seen.
HELD_OUT = "stride_0.40"
# Validation gaits for leave-one-speed-out. Each one is hidden in turn and the network
# trains on the others. They are spread over the range, and the slowest and fastest gaits
# always stay in training so every validation speed is between two training speeds.
FOLDS = ("stride_0.28", "stride_0.36", "stride_0.48")

MID = (MOTOR_HI + MOTOR_LO) / 2         # middle of each motor's range
HALF = 1.1 * (MOTOR_HI - MOTOR_LO) / 2  # half the range + 10%, so a motor limit becomes 0.91 instead of 1


def load_frames(run):
    """Read data/ga_gaits/<run>.csv as a (300, 24) array of angles in radians."""
    return np.loadtxt(os.path.join(GA_DIR, run + ".csv"), delimiter=",", skiprows=1)


def scale(angles):
    """Angles to network targets. Each joint uses its own range so no joint counts more than another."""
    return (np.asarray(angles) - MID) / HALF


def unscale(y):
    """Network outputs back to angles, clipped to the motor limits."""
    return np.clip(MID + HALF * np.asarray(y), MOTOR_LO, MOTOR_HI)


def inputs(speed, speed_mean, speed_std, n=FRAMES):
    """Network inputs for one whole cycle at this speed, shape (n, 3)."""
    # sin and cos of the phase instead of the frame number, so frame 299 and frame 0
    # (which follow each other in the walk) also get inputs that are close together
    phase = 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.sin(phase), np.cos(phase), np.full(n, (speed - speed_mean) / speed_std)])


def neighbours(run, exclude=()):
    """The closest slower and faster gaits to run (not using any in exclude)."""
    others = sorted((r for r in RUNS if r != run and r not in exclude), key=RUNS.get)
    lower = [r for r in others if RUNS[r] < RUNS[run]]
    upper = [r for r in others if RUNS[r] > RUNS[run]]
    return lower[-1], upper[0]


def blend(run, exclude=()):
    """Baseline with no learning: guess the gait by mixing the two neighbouring gaits by speed.
    The network is compared with this."""
    lo, hi = neighbours(run, exclude)
    w = (RUNS[run] - RUNS[lo]) / (RUNS[hi] - RUNS[lo])
    return (1 - w) * load_frames(lo) + w * load_frames(hi)


def build(held_out=HELD_OUT, val_run=None):
    """Make the train, validation and test sets.

    If val_run is given, that gait is the validation set (one leave-one-speed-out fold).
    If it is None, every gait except the test one is used for training (the final model)
    and the validation set is just the training set again, so we still get a loss curve.
    We didn't use a random split of frames for validation because frames next to each
    other are almost the same, so the validation error would look much better than it is.
    """
    non_test = [r for r in RUNS if r != held_out]
    # the speed input is normalised with the mean and std of the non-test speeds
    speeds = np.array([RUNS[r] for r in non_test])
    mean, std = float(speeds.mean()), float(speeds.std())
    train_runs = [r for r in non_test if r != val_run]
    X = np.vstack([inputs(RUNS[r], mean, std) for r in train_runs])
    Y = np.vstack([scale(load_frames(r)) for r in train_runs])
    if val_run is None:
        X_val, Y_val = X, Y
    else:
        X_val, Y_val = inputs(RUNS[val_run], mean, std), scale(load_frames(val_run))
    return {"X_train": X, "Y_train": Y, "X_val": X_val, "Y_val": Y_val,
            "X_test": inputs(RUNS[held_out], mean, std), "Y_test": scale(load_frames(held_out)),
            "speed_mean": mean, "speed_std": std, "train_runs": train_runs, "held_out": held_out}


if __name__ == "__main__":
    # a few quick checks that the data is what we think it is
    d = build()
    assert d["X_train"].shape == ((len(RUNS) - 1) * FRAMES, 3) and d["Y_train"].shape[1] == 24
    assert d["X_test"].shape == (FRAMES, 3)
    assert np.abs(d["Y_train"]).max() <= 1 / 1.1 + 1e-6                      # targets fit inside tanh
    f = load_frames(FOLDS[0])
    assert np.allclose(unscale(scale(f)), f)                                   # scale then unscale gives the angles back
    assert not np.any(np.isclose(d["X_train"][:, 2], d["X_test"][0, 2]))       # the test speed is never trained on
    fold = build(val_run=FOLDS[0])
    assert len(fold["X_train"]) == (len(RUNS) - 2) * FRAMES                    # a fold also leaves out its validation gait
    assert all(HELD_OUT not in neighbours(f, (HELD_OUT,)) for f in FOLDS)      # fold baselines never use the test gait
    print(f"speed_data self-check passed: {len(d['X_train'])} training frames from {len(d['train_runs'])} gaits, "
          f"test gait {HELD_OUT} = {RUNS[HELD_OUT]:.3f} m/cycle")
