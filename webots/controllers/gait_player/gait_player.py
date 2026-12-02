"""Play a joint-angle CSV on the Webots spider.

The controller takes a run name or CSV path and a cycle duration.
Use start=pose to begin in the first pose or quit=N to stop after N cycles.
"""
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "..", "..", "outputs")             # the project folder's outputs/
SETTLE_SECONDS = 1.5


def load_gait(path):
    """-> (motor names, frames as lists of floats)."""
    with open(path) as f:
        rows = list(csv.reader(f))
    names, frames = rows[0], [[float(v) for v in r] for r in rows[1:] if r]
    if not frames or any(len(r) != len(names) for r in frames):
        raise ValueError(f"{path}: expected a header of motor names and rows of {len(names)} angles")
    return names, frames


LINE_CYCLES = 2            # the line walked is the direction travelled over the first LINE_CYCLES cycles


def main():
    args = sys.argv[1:]
    words = [a for a in args if "=" in a]
    pos = [a for a in args if a not in words]
    run = pos[0] if pos else "run0"
    period = float(pos[1]) if len(pos) > 1 else 2.0
    start_pose = "start=pose" in words      # begin in the first pose, as gait_measure does for the GA's stride gaits
    quit_after = next((int(w.split("=")[1]) for w in words if w.startswith("quit=")), None)
    path = run if run.endswith(".csv") else os.path.join(RUNS, run, "best_gait.csv")
    names, frames = load_gait(path)
    print(f"gait_player: {len(frames)} frames from {os.path.normpath(path)}, {period:.1f} s per cycle", flush=True)

    if quit_after or start_pose:
        from controller import Supervisor
        robot = Supervisor()
    else:
        from controller import Robot
        robot = Robot()
    step = int(robot.getBasicTimeStep())
    motors = [robot.getDevice(n) for n in names]
    gps = robot.getDevice("gps")
    gps.enable(step)

    def command(angles):
        for m, a in zip(motors, angles):
            m.setPosition(a)

    if start_pose:
        # Place the robot in frame zero with the lowest foot 14 mm above the floor.
        sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
        import numpy as np
        from part2_nn.kinematics import forward_kinematics
        body = robot.getSelf()
        x, y, _ = body.getField("translation").getSFVec3f()
        height = -forward_kinematics(np.array(frames[0]))[:, 3, 2].min() + 0.014
        body.getField("translation").setSFVec3f([x, y, float(height)])
        for name, angle in zip(names, frames[0]):
            body.getFromProtoDef("GA_" + name).setJointPosition(angle)
        command(frames[0])
        body.resetPhysics()

    n, start, prev, line, cycle = len(frames), None, None, 0.0, -1   # line: direction (rad) in the world
    while robot.step(step) != -1:
        t = robot.getTime()
        if t < SETTLE_SECONDS:
            command(frames[0])
            continue
        pos = gps.getValues()
        start = start or pos
        phase = (t - SETTLE_SECONDS) / period * n
        k, w = int(phase), phase - int(phase)
        if k // n != cycle:
            cycle = k // n
            dx, dy = pos[0] - start[0], pos[1] - start[1]
            if cycle == LINE_CYCLES:
                line = math.atan2(dy, dx)
            fwd = dx * math.cos(line) + dy * math.sin(line)
            side = -dx * math.sin(line) + dy * math.cos(line)
            heading = 0.0
            if prev:                                      # travel direction over the last cycle
                heading = (math.atan2(pos[1] - prev[1], pos[0] - prev[0]) - line + math.pi) % (2 * math.pi) - math.pi
            prev = pos
            print(f"{run}: cycle {cycle:3d}: forward {fwd:+.3f} m  sideways {side:+.3f} m  heading "
                  f"{math.degrees(heading):+.1f} deg  body height {pos[2]:.3f}", flush=True)
            if quit_after and cycle >= quit_after:
                robot.simulationQuit(0)
        a, b = frames[k % n], frames[(k + 1) % n]
        command([u + w * (v - u) for u, v in zip(a, b)])


if __name__ == "__main__":
    main()
