"""Generate a gait from the trained speed network at any speed.

    cd "Group 8 - Course Work"
    python -m part2_nn.predict                    # the held-out test speed -> outputs/nn_speed_<speed>/
    python -m part2_nn.predict 0.18 0.24 0.30

This is the network as the controller: give it a speed, it gives every joint angle of one cycle (one forward
pass per frame: input [sin phase, cos phase, normalised speed] -> 24 angles). It writes the same
best_gait.csv format as the GA (header of motor names, 300 rows of motor angles), so the network's gaits are
walked exactly like the GA's: python -m part2_nn.benchmark compares them in Webots, and the Webots
gait_player plays one (webots/worlds/spider.wbt, controllerArgs ["nn_speed_0.300" "4.8" "start=pose"]: the
GA gaits' 4.8 s per cycle, starting in the first pose).
"""
import json
import os
import sys

import numpy as np

from part2_nn import nn
from part2_nn.kinematics import FRAMES, MOTOR_HI, MOTOR_LO
from part2_nn.webots import GA_PERIOD_S, save_gait

MAX_JOINT_SPEED = 1.9       # rad/s: the GA rejects gaits at or above this (Webots' motors allow 2.0)
from part2_nn.speed_data import HELD_OUT, ROOT, RUNS, inputs, unscale
from part2_nn.train_speed import MODEL_PATH


def gait_for_speed(speed, model_path=MODEL_PATH):
    """Speed in metres per cycle -> (300, 24) motor angles from the saved network. Warns when the speed lies
    outside the training speeds: there the network extrapolates and its gait is a guess."""
    if not np.isfinite(speed):
        raise ValueError(f"speed must be a finite number of metres per cycle, got {speed}")
    model, extra = nn.load(model_path)
    if "speed_min" in extra and not float(extra["speed_min"]) <= speed <= float(extra["speed_max"]):
        print(f"warning: {speed:.3f} m/cycle is outside the training speeds "
              f"{float(extra['speed_min']):.3f}-{float(extra['speed_max']):.3f}: the network extrapolates", flush=True)
    x = inputs(speed, float(extra["speed_mean"]), float(extra["speed_std"]))
    return unscale(model.forward(x))


def peak_joint_speed(frames):
    """Fastest joint (rad/s) at the GA's 4.8 s per cycle: largest change between neighbouring frames, the loop
    seam included."""
    return np.abs(np.roll(frames, -1, axis=0) - frames).max() * len(frames) / GA_PERIOD_S


def write_gait(speed, model_path=MODEL_PATH, name=None):
    """Generate the gait for `speed` (m per cycle) and save it as outputs/<name>/best_gait.csv (default name
    nn_speed_<speed, 3 decimals>) in the GA's format, checked to be 300 x 24 legal motor angles -> the folder
    (what webots.walk takes)."""
    folder = os.path.join(ROOT, "outputs", name or f"nn_speed_{speed:.3f}")
    info = os.path.join(folder, "nn_info.json")
    if os.path.exists(info):            # the name keeps 3 decimals: don't overwrite a gait made for another speed
        with open(info) as f:
            old = json.load(f)["requested_speed_m_per_cycle"]
        if old != speed:
            raise FileExistsError(f"{folder} already holds the gait for {old} m/cycle: ask for {old}, or delete it first")
    frames = gait_for_speed(speed, model_path)
    if (frames.shape != (FRAMES, 24) or not np.isfinite(frames).all()       # NaN passes every < and > test
            or (frames < MOTOR_LO).any() or (frames > MOTOR_HI).any()):
        raise ValueError(f"network gait for {speed} is not {FRAMES} x 24 legal, finite motor angles")
    rate = peak_joint_speed(frames)
    if rate >= MAX_JOINT_SPEED:
        print(f"warning: network gait for {speed:.3f} moves a joint at {rate:.2f} rad/s, at or above the GA's "
              f"{MAX_JOINT_SPEED} rad/s limit", flush=True)
    out = save_gait(os.path.basename(folder), frames)
    with open(os.path.join(out, "nn_info.json"), "w") as f:
        json.dump({"source": "part2_nn speed network", "model": os.path.relpath(model_path, ROOT),
                   "requested_speed_m_per_cycle": speed}, f, indent=1)
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:] or [str(RUNS[HELD_OUT])]:
        print(write_gait(float(arg)))
