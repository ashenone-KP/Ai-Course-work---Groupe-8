"""Uses the trained network to make a gait for any walking speed.

Run  python -m part2_nn.predict 0.30
This saves outputs/nn_speed_0.300/best_gait.csv, which the Webots gait_player can play.
With no speed given it makes the gait for the test speed.
"""
import sys

import numpy as np

from part2_nn import nn
from part2_nn.speed_data import HELD_OUT, RUNS, inputs, unscale
from part2_nn.train_speed import MODEL_PATH
from part2_nn.webots import GA_PERIOD_S, save_gait

MAX_JOINT_SPEED = 1.9       # rad/s, the same limit the GA used (the Webots motors allow 2.0)


def gait_for_speed(speed, model_path=MODEL_PATH):
    """Run the network for one speed (m per cycle) and return the 300 x 24 joint angles in radians."""
    model, extra = nn.load(model_path)
    # outside the training speeds the network is extrapolating, so we don't trust the gait as much
    if not float(extra["speed_min"]) <= speed <= float(extra["speed_max"]):
        print(f"warning: {speed:.3f} m/cycle is outside the training speeds "
              f"{float(extra['speed_min']):.3f}-{float(extra['speed_max']):.3f}", flush=True)
    x = inputs(speed, float(extra["speed_mean"]), float(extra["speed_std"]))
    return unscale(model.forward(x))


def peak_joint_speed(frames):
    """Fastest joint movement in rad/s when the gait is played at the GA's 4.8 s per cycle.
    Uses the biggest change between two frames, including the jump from the last frame back to the first."""
    return np.abs(np.roll(frames, -1, axis=0) - frames).max() * len(frames) / GA_PERIOD_S


def write_gait(speed, model_path=MODEL_PATH, name=None):
    """Make the gait for a speed and save it as outputs/<name>/best_gait.csv. Returns the folder."""
    frames = gait_for_speed(speed, model_path)
    # unscale() already keeps the angles inside the motor limits, but a NaN would get through
    if not np.isfinite(frames).all():
        raise ValueError("the network gave NaN angles")
    rate = peak_joint_speed(frames)
    if rate >= MAX_JOINT_SPEED:
        print(f"warning: the gait for {speed:.3f} m/cycle moves a joint at {rate:.2f} rad/s, "
              f"over our {MAX_JOINT_SPEED} rad/s limit", flush=True)
    return save_gait(name or f"nn_speed_{speed:.3f}", frames)


if __name__ == "__main__":
    # speeds from the command line, or the test speed if none are given
    speeds = [float(arg) for arg in sys.argv[1:]] or [RUNS[HELD_OUT]]
    for speed in speeds:
        print(write_gait(speed))
