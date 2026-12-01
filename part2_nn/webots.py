"""Gait files and Webots: save a gait, walk gaits headless in Webots, read back what happened.
(Used by measure_speeds, predict and benchmark.)

Everything Webots needs is in this repository: webots/worlds/spider.wbt (the course's world, its standing
start state kept), webots/protos/SpiderOctopod.proto and the measuring controller
webots/controllers/gait_measure. A gait is a folder holding best_gait.csv (a header of motor names, then
300 rows of 24 motor angles). walk() writes a temporary copy of the world whose robot runs gait_measure on
that folder, runs Webots headless, and parses the controller's line
"measure <folder>: forward +x.xxx slide +x.xxx pitch +x.xxx fell +x ..." plus its path line (heading).
"""
import json
import os
import queue
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from part2_nn.kinematics import MOTOR_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the project folder
WORLDS = os.path.join(ROOT, "webots", "worlds")
# Webots R2025a's default install folder on Windows; set WEBOTS_EXE when it is elsewhere
WEBOTS = os.environ.get("WEBOTS_EXE", os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Webots",
                                                   "msys64", "mingw64", "bin", "webots.exe"))
CYCLES = 4                  # gait cycles per walk, the length every reference result uses
# How the GA's gaits must be played (data/ga_gaits/cycle.json, written with the gaits); the network's gaits copy
# the GA's, so they are played the same way:
#   period_s  seconds per 300-frame cycle: a gait is only the same gait at the pace it was made for
#   start     "pose": begin in the gait's first pose at the body height it implies (gaits whose foot lift was
#             planned for that height); "stand": stand up, then move into the first pose
_CYCLE = os.path.join(ROOT, "data", "ga_gaits", "cycle.json")
_GA = json.load(open(_CYCLE)) if os.path.exists(_CYCLE) else {}
GA_PERIOD_S = _GA.get("period_s", 2.0)
GA_START = _GA.get("start", "stand")
PARALLEL = 6                # Webots instances at once
TIMEOUT_S = 900             # one 4-cycle walk takes well under a minute; this only catches a hung Webots
# Each Webots instance needs its own port for its controller. Left to choose, instances started at the same
# time all fell back to the same port (1238) and a controller connected to the wrong one and crashed; so
# every walk takes a free port from this pool (12 > PARALLEL) and returns it when done.
_PORTS = queue.Queue()
for _p in range(1240, 1252):
    _PORTS.put(_p)


def save_gait(name, angles):
    """Write angles (300, 24) to outputs/<name>/best_gait.csv, the format the GA writes and both Webots
    controllers read (header of motor names, then one row per frame) -> the folder."""
    folder = os.path.join(ROOT, "outputs", name)
    os.makedirs(folder, exist_ok=True)
    np.savetxt(os.path.join(folder, "best_gait.csv"), angles, delimiter=",", fmt="%.6f",
               header=",".join(MOTOR_NAMES), comments="")
    return folder


def walk(run_dir, cycles=CYCLES, period=None, start=None):
    """Walk <run_dir>/best_gait.csv in Webots (headless) for `cycles` cycles of `period` seconds, starting the way
    `start` says (defaults: how the GA gaits are played) -> {"forward", "slide", "pitch", "fell", "heading_deg", ...}.
    Raises RuntimeError naming the gait if Webots hangs or prints no usable measurement."""
    period, start = period or GA_PERIOD_S, start or GA_START
    run = os.path.abspath(run_dir).replace("\\", "/")          # forward slashes: the path goes into a .wbt string
    with open(os.path.join(WORLDS, "spider.wbt")) as f:
        world = f.read()
    world = re.sub(r'^  controller ".*"$', '  controller "gait_measure"', world, flags=re.M)
    world = re.sub(r"^  controllerArgs .*$",
                   f'  controllerArgs ["{run}" "cycles={cycles}" "period={period}" "start={start}"]', world, flags=re.M)
    path = os.path.join(WORLDS, f"_walk_{os.path.basename(run)}.wbt")      # temp world next to the protos
    with open(path, "w") as f:
        f.write(world)
    port = _PORTS.get()
    try:
        out = subprocess.run([WEBOTS, f"--port={port}", "--batch", "--mode=fast", "--stdout", "--stderr",
                              "--minimize", "--no-rendering", path],
                             capture_output=True, text=True, timeout=TIMEOUT_S).stdout
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{run}: Webots did not finish within {TIMEOUT_S} s") from None
    finally:
        _PORTS.put(port)
        try:
            os.remove(path)
        except OSError:                                         # Webots may still hold it; never hide the real error
            pass
    line = next((l for l in out.splitlines() if f"measure {run}:" in l), None)
    if line is None:
        raise RuntimeError(f"{run}: no measure line from Webots:\n{out[-2000:]}")
    # values are printed as +1.234; nan/inf (physics blew up) are read too, then rejected below
    m = {k: float(v) for k, v in re.findall(r"(\w+) ([+-](?:[\d.]+|nan|inf))", line.split(":", 2)[-1])}
    if not np.isfinite(m.get("forward", np.nan)):
        raise RuntimeError(f"{run}: unusable measurement: {line}")
    head = re.search(rf"path {re.escape(run)}:.*heading ([+-][\d.]+) deg", out)
    m["heading_deg"] = float(head.group(1)) if head else np.nan
    return m


def walk_all(folders, period=None, start=None):
    """Walk every folder, PARALLEL at a time -> {folder: measurements, or None if that walk failed}.
    A failed walk is printed and skipped, so one bad gait does not throw away all the other results."""
    def safe(folder):
        try:
            return walk(folder, period=period, start=start)
        except RuntimeError as e:
            print(f"walk failed: {e}", flush=True)
            return None

    folders = list(folders)
    with ThreadPoolExecutor(PARALLEL) as pool:
        return dict(zip(folders, pool.map(safe, folders)))
