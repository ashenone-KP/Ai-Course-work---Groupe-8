"""Webots controller for Part 1: plays the GA's gait on the robot with physics turned on.

It reads gait_webots_rad.csv and retarget_metrics.json from this folder (both are written
by run_part1.py). After every cycle it prints a GA_CYCLE line with how far the robot walked.
The controller argument --cycles N stops the simulation after N cycles (0 keeps walking).
"""
import argparse
import csv
import json
import math
from pathlib import Path

from controller import Supervisor     # Webots gives controllers this module

HERE = Path(__file__).resolve().parent
LEGS = ("L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1")
MOTORS = [f"{leg}_{joint}" for leg in LEGS
          for joint in ("hip_joint", "thigh_joint", "knee_joint")]


def read_cycle():
    """Load the 300 frames of motor angles and the timing info."""
    with (HERE / "gait_webots_rad.csv").open(newline="") as file:
        # read the columns by motor name, the Phase column is not needed here
        frames = [tuple(float(row[name]) for name in MOTORS) for row in csv.DictReader(file)]
    metadata = json.loads((HERE / "retarget_metrics.json").read_text())
    return frames, metadata


def command(motors, q):
    """Send one frame of target angles (radians) to the 24 motors."""
    for motor, angle in zip(motors, q):
        motor.setPosition(angle)


def run(robot, args):
    frames, metadata = read_cycle()
    # one gait frame is 16 ms and one simulation step is 8 ms, so every frame is held for 2 steps
    tick = int(robot.getBasicTimeStep())
    ticks_per_frame = round(1000 * metadata["sample_seconds"] / tick)
    motors = [robot.getDevice(name) for name in MOTORS]
    sensors = [robot.getDevice(name + "_sensor") for name in MOTORS]    # the angles the joints really reach
    for motor, sensor in zip(motors, sensors):
        motor.setVelocity(min(1.9, motor.getMaxVelocity()))            # same speed limit the GA checked
        sensor.enable(tick)

    # Start the robot straight in the first pose at the right body height, using the GA_ joint
    # names we added in the proto. After that only the motors and the physics move it.
    body = robot.getSelf()
    xyz = body.getField("translation")
    start = xyz.getSFVec3f()
    xyz.setSFVec3f([start[0], start[1], metadata["initial_body_height_m"]])
    for name, angle in zip(MOTORS, frames[0]):
        body.getFromProtoDef("GA_" + name).setJointPosition(angle)
    command(motors, frames[0])
    body.resetPhysics()
    # let it settle for 0.8 s before we start measuring
    for _ in range(round(800 / tick)):
        if robot.step(tick) == -1:
            return None
    origin = body.getPosition()
    print("GA playback ready: 300 frames, 24 motors, physics enabled.", flush=True)

    counts = 0
    report = None
    while not args.cycles or counts < args.cycles:
        min_z = math.inf
        max_tilt = 0.0
        squared_error = 0.0
        for q in frames:
            command(motors, q)
            for _ in range(ticks_per_frame):
                if robot.step(tick) == -1:
                    return None
            p = body.getPosition()
            min_z = min(min_z, p[2])
            # orientation[8] says how much the robot's up axis points up (1 = flat), as a tilt angle
            max_tilt = max(max_tilt, math.degrees(math.acos(
                max(-1.0, min(1.0, body.getOrientation()[8])))))
            # how far the joints are from where we told them to go
            squared_error += sum((sensor.getValue() - target) ** 2
                                 for sensor, target in zip(sensors, q))
        counts += 1
        p = body.getPosition()
        # the distance is from the settled start, the other numbers are for the last cycle only
        report = {"cycles": counts, "frames_per_cycle": len(frames), "motors": len(motors),
                  "forward_m": p[0] - origin[0], "lateral_m": p[1] - origin[1],
                  "min_body_z_m_last_cycle": min_z, "max_tilt_deg_last_cycle": max_tilt,
                  "rms_motor_error_rad_last_cycle": math.sqrt(squared_error / (len(frames) * len(motors)))}
        print("GA_CYCLE " + json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=0, help="stop after this many cycles, 0 keeps walking")
    args = parser.parse_args()
    robot = Supervisor()
    report = run(robot, args)
    if args.cycles and report is not None:
        robot.simulationQuit(0)


if __name__ == "__main__":
    main()
