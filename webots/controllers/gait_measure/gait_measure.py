"""Webots controller that measures how well a gait walks (part2_nn/webots.py starts it).

It plays best_gait.csv from the folder it is given for a few cycles and prints one
"measure" line that webots.py reads: distance walked forward, how much the feet slide,
body tilt, how many legs never step, whether it fell over and the change of heading.
The controllerArgs are the gait folder, then cycles=, period= and start=.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))      # the project folder
sys.path.insert(0, ROOT)                                             # so we can import our kinematics code

import numpy as np                                                   # noqa: E402
from controller import Supervisor                                    # noqa: E402

from part2_nn.kinematics import LEGS, MOTOR_NAMES, SIDE, forward_kinematics   # noqa: E402

PERIOD_S = 2.0              # seconds per gait cycle, webots.py passes period=4.8 for our gaits
SETTLE_S = 1.5              # time to go from standing into the first pose
START_POSE = False          # start=pose: put the robot straight into the first pose instead
POSE_SETTLE_S = 0.8         # time to settle after that (same as the GA playback controller)
FOOT_CLEARANCE = 0.014      # the lowest foot starts 1.4 cm above the floor (same as the GA playback)
STAND = np.tile([0.0, -1.07, 0.58], 8) * np.repeat(SIDE, 3)          # the robot's normal standing pose
CONTACT_Z = 0.04            # a foot lower than 4 cm counts as touching the floor (the foot tip has a 2 cm radius)
MIN_LIFT = 0.05             # a leg only counts as stepping if its foot lifts at least 5 cm


def leg_metrics(pos, rot, angles):
    """Work out what the feet really did from the recorded body position (T, 3), orientation (T, 3, 3)
    and measured joint angles (T, 24). For every leg: highest lift, time on the floor, whether it
    steps, and how far it slid while on the floor."""
    # foot positions in the world = body position + body rotation x foot position on the body
    feet = pos[:, None, :] + np.einsum("tij,tlj->tli", rot, forward_kinematics(angles)[:, :, 3, :])
    z, xy = feet[..., 2], feet[..., :2]
    contact = z < CONTACT_Z
    lift = z.max(axis=0)
    stepping = contact.any(axis=0) & (~contact).any(axis=0) & (lift >= MIN_LIFT)
    # sliding = how far a foot moves over the ground while it is on the floor in two steps in a row
    both = contact[1:] & contact[:-1]
    slide = (np.linalg.norm(np.diff(xy, axis=0), axis=-1) * both).sum(axis=0)
    return {"lift": lift, "touch": contact.mean(axis=0), "stepping": stepping, "slide": slide}


class Walker:
    """The robot with its 24 motors and sensors, and a saved standing state to start every walk from."""

    def __init__(self):
        self.sup = Supervisor()
        self.dt = int(self.sup.getBasicTimeStep())
        self.robot = self.sup.getSelf()
        self.motors = [self.sup.getDevice(n) for n in MOTOR_NAMES]
        self.sensors = [self.sup.getDevice(n + "_sensor") for n in MOTOR_NAMES]
        for sensor in self.sensors:
            sensor.enable(self.dt)
        self.command(STAND)                              # stand up, then save this as the start
        self.wait(2.0)
        self.robot.saveState("start")

    def command(self, angles):
        """Send 24 target angles to the motors."""
        for m, a in zip(self.motors, angles):
            m.setPosition(float(a))

    def wait(self, seconds):
        """Run the simulation for some seconds (stops if Webots is closed)."""
        for _ in range(int(seconds * 1000 / self.dt)):
            if self.sup.step(self.dt) == -1:
                raise SystemExit(0)

    def pose(self):
        """Body position (x, y, z), heading (yaw) and how upright it is (1 = flat)."""
        x, y, z = self.robot.getPosition()
        r = self.robot.getOrientation()                  # 3x3 rotation matrix as a list of 9
        return x, y, z, math.atan2(r[3], r[0]), r[8]

    def walk(self, frames, cycles):
        """Play the gait for some cycles from the saved start and return the measurements."""
        self.robot.loadState("start")
        self.robot.resetPhysics()
        if START_POSE:
            # The GA gaits plan the foot lift for the body height of their first pose, so we put
            # the body at that height and set the joints straight to the first pose. Standing up
            # from the crouch instead leaves the body lower and the feet scrape the floor.
            x, y, _ = self.robot.getField("translation").getSFVec3f()
            height = -forward_kinematics(frames[0])[:, 3, 2].min() + FOOT_CLEARANCE
            self.robot.getField("translation").setSFVec3f([x, y, float(height)])
            for name, angle in zip(MOTOR_NAMES, frames[0]):
                self.robot.getFromProtoDef("GA_" + name).setJointPosition(float(angle))
            self.command(frames[0])
            self.robot.resetPhysics()
            self.wait(POSE_SETTLE_S)
        else:
            self.command(frames[0])
            self.wait(SETTLE_S)
        x0, y0, _, yaw0, _ = self.pose()
        x, y = x0, y0
        n = len(frames)
        fell, track = False, []
        for s in range(int(cycles * PERIOD_S * 1000 / self.dt)):
            # each step lasts the world's time step (Webots' default 32 ms in spider.wbt), not one 16 ms frame, so blend the two nearest frames
            phase = s * self.dt / 1000 / PERIOD_S * n
            k, w = int(phase), phase - int(phase)
            self.command(frames[k % n] * (1 - w) + frames[(k + 1) % n] * w)
            if self.sup.step(self.dt) == -1:
                raise SystemExit(0)
            x, y, z, yaw, up = self.pose()
            track.append((self.robot.getPosition(), self.robot.getOrientation(),
                          [sensor.getValue() for sensor in self.sensors]))
            if up < 0.5:                                 # tilted more than 60 degrees, it has fallen over
                fell = True
                break
        dx, dy = x - x0, y - y0
        c, s_ = math.cos(yaw0), math.sin(yaw0)           # distances are measured along the starting heading
        rot = np.array([t[1] for t in track]).reshape(-1, 3, 3)
        legs = leg_metrics(np.array([t[0] for t in track]), rot, np.array([t[2] for t in track]))
        pitch = -np.arcsin(np.clip(rot[:, 2, 0], -1, 1))    # nose up or down (rad)
        # heading change at the end of the last full cycle (unwrap so it doesn't jump at +-180 degrees)
        yaws = np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))
        end = len(yaws) // cycles * cycles - 1
        return {"forward": dx * c + dy * s_,
                "slide": float(legs["slide"].sum()),
                "pitch": float(np.abs(pitch).mean()),
                "idle_legs": float((~legs["stepping"]).sum()),
                "fell": float(fell),
                "heading_deg": round(float(np.degrees(yaws[end] - yaw0)), 1),
                "legs": legs}


def report(run, m):
    """Print the measure line for webots.py, then one line per leg for us to look at."""
    legs = m.pop("legs")
    print(f"measure {run}: " + "  ".join(f"{k} {v:+.3f}" for k, v in m.items()), flush=True)
    for i, leg in enumerate(LEGS):
        print(f"  {leg}: lift {legs['lift'][i]:.3f} m  on floor {legs['touch'][i]:.0%}  "
              f"slide {legs['slide'][i]:.3f} m  stepping {bool(legs['stepping'][i])}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    keys = ("cycles", "period", "start")
    options = dict(a.split("=", 1) for a in args if "=" in a and a.split("=", 1)[0] in keys)
    run = next(a for a in args if a.split("=", 1)[0] not in keys)
    cycles = int(options.get("cycles", 4))
    PERIOD_S = float(options.get("period", PERIOD_S))     # walk() uses these two globals
    START_POSE = options.get("start") == "pose"
    folder = run if os.path.isabs(run) else os.path.join(ROOT, run)
    walker = Walker()
    try:
        frames = np.loadtxt(os.path.join(folder, "best_gait.csv"), delimiter=",", skiprows=1)
        report(run, walker.walk(frames, cycles))
        walker.wait(0.5)                                 # give Webots time to pass on the printout before quitting
    finally:
        walker.sup.simulationQuit(0)                     # always quit, even after an error
