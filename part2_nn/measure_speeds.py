"""Measures how fast each GA gait really walks in Webots.

These speeds are the speed input the network is trained with, so the labels come
from the physics and not just from the stride length we asked the GA for.

Run  python -m part2_nn.measure_speeds          (needs Webots, takes a few minutes)
     python -m part2_nn.measure_speeds --check  (only tests the CSV check, no Webots)
It writes data/ga_gaits/speeds.json and data/ga_gaits/physics_check.txt.
"""
import glob
import json
import os
import sys

import numpy as np

from part2_nn.kinematics import FRAMES, MOTOR_HI, MOTOR_LO, MOTOR_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the project folder
GA_DIR = os.path.join(ROOT, "data", "ga_gaits")
SPEEDS = os.path.join(GA_DIR, "speeds.json")
MIN_GAITS = 6       # 1 test gait + 3 validation gaits + the slowest and fastest for training


def check(path):
    """Load a gait CSV and check it is in the GA's format (motor names, 300 x 24 angles in radians)."""
    with open(path) as f:
        header = f.readline().strip().split(",")
    if header != MOTOR_NAMES:
        raise ValueError(f"{path}: the first row should be the 24 motor names")
    frames = np.loadtxt(path, delimiter=",", skiprows=1)
    if frames.shape != (FRAMES, 24):
        raise ValueError(f"{path}: expected {FRAMES} rows of 24 angles, got {frames.shape}")
    if not np.isfinite(frames).all():          # checked first because NaN would pass the limit test
        raise ValueError(f"{path}: has NaN or infinite angles")
    if (frames < MOTOR_LO).any() or (frames > MOTOR_HI).any():
        raise ValueError(f"{path}: angles outside the motor limits (degrees instead of radians?)")
    return frames


def read_cycle():
    """How the GA gaits are played (seconds per cycle and how they start), from cycle.json."""
    with open(os.path.join(GA_DIR, "cycle.json")) as f:
        return json.load(f)


def main():
    """Walk every gait in data/ga_gaits in Webots, print a table and save the speeds."""
    from part2_nn.webots import CYCLES, save_gait, walk_all      # only needed here, the rest works without Webots
    files = sorted(glob.glob(os.path.join(GA_DIR, "*.csv")))
    if not files:
        raise SystemExit(f"no gaits in {GA_DIR}")
    print(f"{len(files)} gait files: {', '.join(os.path.basename(f) for f in files)}", flush=True)
    names = [os.path.splitext(os.path.basename(p))[0] for p in files]
    frames = {n: check(p) for n, p in zip(names, files)}
    folders = {n: save_gait("ga_" + n, f) for n, f in frames.items()}
    walked = walk_all(folders.values())
    speeds, left_out = {}, []
    table = [f"The GA's gaits walked {CYCLES} cycles in Webots (self-collision on): validation in physics", "",
             f"{'gait':24s} {'m/cycle':>8s} {'forward':>8s} {'slide':>7s} {'tilt':>6s} {'heading':>8s} {'legs stepping':>14s}"]
    for n, folder in folders.items():
        m = walked[folder]
        # a gait that failed, fell over or didn't move forward can't be used as training data
        if m is None or m["fell"] or m["forward"] <= 0:
            left_out.append(n)
            why = "walk failed" if m is None else "fell" if m["fell"] else "no forward motion"
            table.append(f"{n:24s} {'-':>8s}   left out: {why}")
            continue
        speeds[n] = round(m["forward"] / CYCLES, 6)          # metres per cycle
        flag = "  <- idle legs: check this gait" if m["idle_legs"] else ""
        table.append(f"{n:24s} {speeds[n]:8.3f} {m['forward']:7.2f}m {m['slide']:6.2f}m "
                     f"{np.degrees(m['pitch']):5.1f}d {m['heading_deg']:+7.1f}d "
                     f"{8 - m['idle_legs']:11.0f}/8{flag}")
    print("\n".join(table))
    v = np.sort(list(speeds.values()))
    if len(v) < 4:          # most likely a Webots problem, so we keep the old speeds.json
        raise SystemExit(f"only {len(v)} gaits worked, {SPEEDS} was not changed. Check the Webots output.")
    if len(v) < MIN_GAITS:
        print(f"warning: only {len(v)} gaits worked, the speed network needs at least {MIN_GAITS}")
    if (np.diff(v) < 0.01).any():
        # this is why strides 0.52 and 0.56 are not in data/ga_gaits: almost the same input
        # with two different target gaits just confuses the network
        print("warning: two gaits are within 0.01 m/cycle of each other, only keep one of them")
    with open(SPEEDS, "w") as fh:
        json.dump({"speeds": speeds, "cycle": read_cycle()}, fh, indent=1)
    with open(os.path.join(GA_DIR, "physics_check.txt"), "w") as fh:
        fh.write("\n".join(table) + "\n")
    print(f"saved {SPEEDS} with {len(speeds)} gaits", "(left out: " + ", ".join(left_out) + ")" if left_out else "")


def self_check():
    """Write a good CSV and some bad ones and make sure check() only accepts the good one."""
    import tempfile
    folder = tempfile.mkdtemp()

    def write(name, frames, header=",".join(MOTOR_NAMES)):
        path = os.path.join(folder, name)
        with open(path, "w") as f:
            f.write(header + "\n" + "\n".join(",".join(f"{a:.6f}" for a in row) for row in frames) + "\n")
        return path

    good = np.zeros((FRAMES, 24))
    with_nan = good.copy()
    with_nan[5, 3] = np.nan
    assert check(write("good.csv", good)).shape == (FRAMES, 24)
    bad = [write("degrees.csv", good + 60.0), write("nan.csv", with_nan), write("short.csv", good[:100]),
           write("header.csv", good, ",".join(reversed(MOTOR_NAMES)))]
    for path in bad:
        try:
            check(path)
        except ValueError:
            continue
        raise AssertionError(f"check() accepted {path}")
    print("Gait CSV checks passed.")


if __name__ == "__main__":
    if "--check" in sys.argv:
        self_check()
    else:
        main()
