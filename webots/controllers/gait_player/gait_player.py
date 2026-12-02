"""Webots controller that plays a gait CSV on the spider so we can watch it.

controllerArgs in spider.wbt: [gait folder in outputs/ (or a .csv path), seconds per cycle, "start=pose"]
Add "quit=N" to close the simulation after N cycles.
"""
import csv
import os
import sys

from controller import Supervisor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")             # the project folder
SETTLE_SECONDS = 1.5                                    # hold the first pose for a moment before walking


def load_gait(path):
    """Read a gait CSV: the first row is the motor names, then one row of angles per frame."""
    with open(path) as f:
        rows = [row for row in csv.reader(f) if row]
    return rows[0], [[float(v) for v in row] for row in rows[1:]]


def main():
    args = sys.argv[1:]
    options = [a for a in args if "=" in a]
    plain = [a for a in args if "=" not in a]
    run = plain[0] if plain else "nn_speed_0.290"
    period = float(plain[1]) if len(plain) > 1 else 2.0
    start_pose = "start=pose" in options
    quit_after = next((int(a.split("=")[1]) for a in options if a.startswith("quit=")), None)
    path = run if run.endswith(".csv") else os.path.join(ROOT, "outputs", run, "best_gait.csv")
    names, frames = load_gait(path)
    print(f"gait_player: {len(frames)} frames from {os.path.normpath(path)}, {period:.1f} s per cycle", flush=True)

    robot = Supervisor()
    step = int(robot.getBasicTimeStep())
    motors = [robot.getDevice(n) for n in names]
    body = robot.getSelf()

    def command(angles):
        for motor, angle in zip(motors, angles):
            motor.setPosition(angle)

    if start_pose:
        # the GA gaits plan the foot lift for the body height of their first pose, so we put the
        # robot straight into that pose at that height (lowest foot 1.4 cm above the floor)
        # instead of letting it stand up from the default crouch
        sys.path.insert(0, ROOT)
        import numpy as np
        from part2_nn.kinematics import forward_kinematics
        x, y, _ = body.getField("translation").getSFVec3f()
        height = -forward_kinematics(np.array(frames[0]))[:, 3, 2].min() + 0.014
        body.getField("translation").setSFVec3f([x, y, float(height)])
        for name, angle in zip(names, frames[0]):
            body.getFromProtoDef("GA_" + name).setJointPosition(angle)
        command(frames[0])
        body.resetPhysics()

    n = len(frames)
    start = None
    cycle = -1
    while robot.step(step) != -1:
        t = robot.getTime()
        if t < SETTLE_SECONDS:
            command(frames[0])
            continue
        if start is None:
            start = body.getPosition()
        # which frame we are at, as a decimal (period seconds per n frames)
        phase = (t - SETTLE_SECONDS) / period * n
        k, w = int(phase), phase - int(phase)
        if k // n != cycle:                             # a new cycle has started, print how far it got
            cycle = k // n
            x, y, z = body.getPosition()
            distance = ((x - start[0]) ** 2 + (y - start[1]) ** 2) ** 0.5
            print(f"{run}: cycle {cycle:3d}: {distance:.3f} m from the start, body height {z:.3f} m", flush=True)
            if quit_after and cycle >= quit_after:
                robot.simulationQuit(0)
        # a step lasts the world's time step (32 ms in spider.wbt), longer than a 16 ms frame, so it
        # usually lands between two frames: blend them
        a, b = frames[k % n], frames[(k + 1) % n]
        command([u + w * (v - u) for u, v in zip(a, b)])


if __name__ == "__main__":
    main()
