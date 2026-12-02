"""Step 1 of the data pipeline: check every GA gait and measure its real speed in Webots.

    cd "Group 8 - Course Work"
    python -m part2_nn.measure_speeds          # -> data/ga_gaits/speeds.json + physics_check.txt
    python -m part2_nn.measure_speeds --check  # self-check of the file check only (no Webots)

Put the GA's gaits in data/ga_gaits/ as <name>.csv, one gait per file, in the format the GA writes:
a header row with the 24 Webots motor names, then 300 rows (one cycle; its length and how a walk starts
are in cycle.json) of 24 motor angles in radians, legs in the brief's order L1 L2 L3 L4 R4 R3 R2 R1,
each (hip, thigh, knee).
For the speed network the gaits should be one family at different speeds (the same GA run at several strides,
ga-part1-python/run_part1.py --sweep), at least MIN_GAITS of them: the network interpolates between
neighbouring speeds, which only means something if neighbouring gaits are similar.

Each gait is checked (shape, motor names, angles inside the motor limits), then walked 4 cycles in
Webots with self-collision on; its speed (forward distance / 4, metres per cycle) is what the network
is given as input: what the gait really does in physics, not what the GA aimed for.
This walk is also the GA's validation in physics. The GA scores its poses mainly on foot positions (how
closely the feet follow its planned walking pattern, plus floor penetration and smoothness), never by walking, so this is where each gait is first checked for
walking: distance, foot sliding, tilt, heading and legs stepping, the same measures the benchmark later
uses for the network. The table is saved next to the gaits as physics_check.txt.
Gaits that fell, failed to run or did not move forward are left out of speeds.json (a partial distance
would pair a normal-looking gait with a wrong speed); they are listed so they can be fixed or removed.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np

from part2_nn.kinematics import FRAMES, MOTOR_HI, MOTOR_LO, MOTOR_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GA_DIR = os.path.join(ROOT, "data", "ga_gaits")
SPEEDS = os.path.join(GA_DIR, "speeds.json")
MIN_GAITS = 6               # test + 3 validation speeds + the slowest and fastest kept for training
LIMIT_TOL = 1e-6            # rounding slack on the motor limits (training targets must fit inside them)


def check(path):
    """-> the gait's (300, 24) angles; raises ValueError with a clear message if the file is not in the GA format."""
    with open(path, encoding="utf-8-sig") as f:          # -sig: a CSV saved from Excel starts with an invisible BOM
        header = f.readline().strip().split(",")
    if header != MOTOR_NAMES:
        raise ValueError(f"{path}: header must be the 24 motor names in order {MOTOR_NAMES[:3]}... got {header[:3]}...")
    frames = np.loadtxt(path, delimiter=",", skiprows=1, encoding="utf-8-sig")
    if frames.shape != (FRAMES, 24):
        raise ValueError(f"{path}: expected {FRAMES} rows x 24 angles, got {frames.shape}")
    if not np.isfinite(frames).all():                    # NaN fails every comparison, so check it before the limits
        raise ValueError(f"{path}: contains NaN or infinite angles")
    if (frames < MOTOR_LO - LIMIT_TOL).any() or (frames > MOTOR_HI + LIMIT_TOL).any():
        raise ValueError(f"{path}: angles outside the motor limits (radians expected, not degrees?)")
    return frames


def gait_id(frames):
    """Fingerprint of a gait's angles (of the numbers, not the file's bytes, so line endings don't change it)."""
    return hashlib.sha256(np.ascontiguousarray(frames, dtype=float).tobytes()).hexdigest()[:16]


def read_cycle():
    """How the gaits are played (data/ga_gaits/cycle.json), or {} for the defaults."""
    path = os.path.join(GA_DIR, "cycle.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def main():
    """Check every gait file, walk each in Webots, print the table and save the usable ones to speeds.json."""
    from part2_nn.webots import CYCLES, save_gait, walk_all      # Webots is only needed here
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
        if m is None or m.get("fell") or m["forward"] <= 0:
            left_out.append(n)
            why = "walk failed" if m is None else "fell" if m.get("fell") else "no forward motion"
            table.append(f"{n:24s} {'-':>8s}   left out: {why}")
            continue
        speeds[n] = round(m["forward"] / CYCLES, 6)
        flag = "  <- idle legs: check this gait" if m.get("idle_legs") else ""
        table.append(f"{n:24s} {speeds[n]:8.3f} {m['forward']:7.2f}m {m.get('slide', np.nan):6.2f}m "
                     f"{np.degrees(m.get('pitch', np.nan)):5.1f}d {m['heading_deg']:+7.1f}d "
                     f"{8 - m.get('idle_legs', 0):11.0f}/8{flag}")
    print("\n".join(table))
    v = np.sort(list(speeds.values()))
    if len(v) < 4:          # fewer than the speed network can train on at all: likely a Webots problem, so keep the old file
        raise SystemExit(f"only {len(v)} gaits measured successfully: {SPEEDS} NOT written (the old one is kept). "
                         "Check the 'walk failed' messages above, or the gaits that fell.")
    if len(v) < MIN_GAITS:
        print(f"warning: only {len(v)} usable gaits; the speed network needs at least {MIN_GAITS}")
    if (np.diff(v) < 0.01).any():
        print("warning: two gaits within 0.01 m/cycle of each other: the network gets near-identical inputs "
              "with different targets; keep one of them")
    with open(SPEEDS, "w") as fh:      # each speed is tied to the gait's angles and how it was played
        json.dump({"speeds": speeds, "gait_ids": {n: gait_id(frames[n]) for n in speeds}, "cycle": read_cycle()},
                  fh, indent=1)
    with open(os.path.join(GA_DIR, "physics_check.txt"), "w") as fh:
        fh.write("\n".join(table) + "\n")
    print(f"saved {SPEEDS} ({len(speeds)} gaits{'; left out: ' + ', '.join(left_out) if left_out else ''})")


def _self_check():
    """check() accepts a good file (also with a BOM) and rejects degrees, a wrong shape and a wrong header."""
    import tempfile
    d = tempfile.mkdtemp()
    good = np.zeros((FRAMES, 24))

    def write(name, frames, header=",".join(MOTOR_NAMES), encoding="utf-8"):
        path = os.path.join(d, name)
        with open(path, "w", encoding=encoding) as f:
            f.write(header + "\n" + "\n".join(",".join(f"{a:.6f}" for a in row) for row in frames) + "\n")
        return path

    assert check(write("good.csv", good)).shape == (FRAMES, 24)
    assert check(write("bom.csv", good, encoding="utf-8-sig")).shape == (FRAMES, 24)
    nan = good.copy()
    nan[5, 3] = np.nan
    for name, frames, header in (("degrees.csv", good + 60.0, ",".join(MOTOR_NAMES)),
                                 ("nan.csv", nan, ",".join(MOTOR_NAMES)),
                                 ("short.csv", good[:100], ",".join(MOTOR_NAMES)),
                                 ("header.csv", good, ",".join(reversed(MOTOR_NAMES)))):
        try:
            check(write(name, frames, header))
        except ValueError:
            continue
        raise AssertionError(f"check() accepted {name}")
    print("measure_speeds self-check passed: good and BOM files accepted; degrees, NaN, short file, wrong header rejected")


if __name__ == "__main__":
    _self_check() if "--check" in sys.argv else main()
