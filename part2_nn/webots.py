"""Runs gaits in Webots without the window so we can measure them from Python.

save_gait() writes a gait in the CSV format our controllers read. walk() plays one gait
with the gait_measure controller and reads back the numbers it prints.
Set WEBOTS_EXE if Webots is not installed in the default place.
"""
import json
import os
import re
import subprocess

import numpy as np

from part2_nn.kinematics import MOTOR_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the project folder
WORLDS = os.path.join(ROOT, "webots", "worlds")
# default install folder of Webots R2025a on Windows
WEBOTS = os.environ.get("WEBOTS_EXE", os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Webots",
                                                   "msys64", "mingw64", "bin", "webots.exe"))
CYCLES = 4                  # every walk is 4 gait cycles long
TIMEOUT_S = 900             # a walk takes well under a minute, this only stops a stuck Webots

# How the GA gaits have to be played (cycle.json is written by run_part1.py --sweep):
# 4.8 s per cycle, starting straight in the first pose. The network copies the GA's
# gaits so its gaits are played the same way.
with open(os.path.join(ROOT, "data", "ga_gaits", "cycle.json")) as f:
    _cycle = json.load(f)
GA_PERIOD_S = _cycle["period_s"]
GA_START = _cycle["start"]


def save_gait(name, angles):
    """Save a (300, 24) gait as outputs/<name>/best_gait.csv and return the folder."""
    folder = os.path.join(ROOT, "outputs", name)
    os.makedirs(folder, exist_ok=True)
    np.savetxt(os.path.join(folder, "best_gait.csv"), angles, delimiter=",", fmt="%.6f",
               header=",".join(MOTOR_NAMES), comments="")
    return folder


def walk(run_dir, cycles=CYCLES, period=None, start=None):
    """Walk the gait in run_dir in Webots (no window) and return the numbers gait_measure printed."""
    period, start = period or GA_PERIOD_S, start or GA_START
    run = os.path.abspath(run_dir).replace("\\", "/")          # forward slashes because it goes into the .wbt file
    # make a copy of our world that uses the gait_measure controller on this gait
    with open(os.path.join(WORLDS, "spider.wbt")) as f:
        world = f.read()
    world = re.sub(r'^  controller ".*"$', '  controller "gait_measure"', world, flags=re.M)
    world = re.sub(r"^  controllerArgs .*$",
                   f'  controllerArgs ["{run}" "cycles={cycles}" "period={period}" "start={start}"]', world, flags=re.M)
    path = os.path.join(WORLDS, f"_walk_{os.path.basename(run)}.wbt")      # in worlds/ so Webots finds our robot proto
    with open(path, "w") as f:
        f.write(world)
    try:
        out = subprocess.run([WEBOTS, "--batch", "--mode=fast", "--stdout", "--stderr", "--minimize",
                              "--no-rendering", path], capture_output=True, text=True, timeout=TIMEOUT_S).stdout
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{run}: Webots did not finish within {TIMEOUT_S} s") from None
    finally:
        os.remove(path)
    line = next((l for l in out.splitlines() if f"measure {run}:" in l), None)
    if line is None:
        raise RuntimeError(f"{run}: no measure line from Webots:\n{out[-2000:]}")
    # the line looks like "measure <run>: forward +1.234  slide +2.345 ...", turn it into a dict
    # (nan or inf can show up if the physics blew up, those walks are rejected just below)
    m = {k: float(v) for k, v in re.findall(r"(\w+) ([+-](?:[\d.]+|nan|inf))", line.split(":", 2)[-1])}
    if not np.isfinite(m.get("forward", np.nan)):
        raise RuntimeError(f"{run}: unusable measurement: {line}")
    return m


def walk_all(folders, period=None, start=None):
    """Walk every folder one after the other. A walk that fails gives None so the rest still count."""
    results = {}
    for folder in folders:
        try:
            results[folder] = walk(folder, period=period, start=start)
        except RuntimeError as e:
            print(f"walk failed: {e}", flush=True)
            results[folder] = None
    return results
