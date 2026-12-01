"""Walk one gait on the Webots spider and print what really happened (a Supervisor controller).

    controllerArgs ["<folder with best_gait.csv>", "cycles=4", "period=4.8", "start=pose"]   (run headless by part2_nn/webots.py)

The gait is a folder (absolute, or relative to the project folder) holding best_gait.csv: a header row of the
24 motor names, then 300 rows of motor angles = one cycle, played in `period` seconds. The robot stands up, that state
is saved, the gait's first pose is taken over 1.5 s, then `cycles` cycles are played, interpolating
between frames every physics step. Every step the body position and orientation and the 24 measured joint
angles are recorded; the feet are placed with the forward kinematics of the measured angles (exact for
rigid links, and it sees a leg blocked by self-collision, which the commanded angles would not).

Prints (one line each, parsed by part2_nn/webots.py):
    measure <run>: forward  drift  turn  min_height  low_time  fell  lift  idle_legs  slide  pitch  nose_down
    path <run>: walked  sideways  heading (deg)  curvature  radius  bow from straight
    one line per leg: lift, time on the floor, slide, stepping
then quits Webots (also when something fails, so a parallel run never waits for its timeout).
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))      # the project folder
sys.path.insert(0, ROOT)

import numpy as np                                                   # noqa: E402 (needs the path above)
from controller import Supervisor                                    # noqa: E402

from part2_nn.kinematics import LEGS, MOTOR_NAMES, SIDE, forward_kinematics   # noqa: E402

PERIOD_S = 2.0              # seconds per gait cycle (300 frames); controllerArgs "period=" overrides it
SETTLE_S = 1.5              # time to move from the standing pose into the gait's first pose
START_POSE = False          # controllerArgs "start=pose": begin in the gait's first pose (see Walker.walk)
POSE_SETTLE_S = 0.8         # settling time after placing the robot in its first pose (as the GA's own playback)
FOOT_CLEARANCE = 0.014      # body placed so the lowest foot is this far above the floor (as the GA's own playback)
STAND = np.tile([0.0, -1.07, 0.58], 8) * np.repeat(SIDE, 3)          # stock standing pose
MIN_BODY_HEIGHT = 0.25      # body centre height (m); the box is 0.3 tall, so below this it sags towards the floor
CONTACT_Z = 0.04            # a foot tip (tibia end, radius 0.02) below this height is on the floor
LIFT_CAP = 0.10             # lift is reported as a share of this (0..1)
MIN_LIFT = 0.05             # a leg "steps" only if its foot touches down and rises at least this high


def leg_metrics(pos, rot, angles):
    """Real foot motion: body position (T,3), orientation (T,3,3) and measured joint angles (T,24) ->
    per-leg peak lift, share of time on the floor, stepping flag and slide distance (feet on the floor
    for two consecutive steps, distance moved over the ground)."""
    feet = pos[:, None, :] + np.einsum("tij,tlj->tli", rot, forward_kinematics(angles)[:, :, 3, :])
    z, xy = feet[..., 2], feet[..., :2]
    contact = z < CONTACT_Z
    lift = z.max(axis=0)
    stepping = contact.any(axis=0) & (~contact).any(axis=0) & (lift >= MIN_LIFT)
    both = contact[1:] & contact[:-1]
    slide = (np.linalg.norm(np.diff(xy, axis=0), axis=-1) * both).sum(axis=0)
    return {"lift": lift, "touch": contact.mean(axis=0), "stepping": stepping, "slide": slide}


class Walker:
    """The robot, its 24 motors and sensors, and a saved standing start state."""

    def __init__(self):
        self.sup = Supervisor()
        self.dt = int(self.sup.getBasicTimeStep())
        self.robot = self.sup.getSelf()
        self.motors = [self.sup.getDevice(n) for n in MOTOR_NAMES]
        self.sensors = [self.sup.getDevice(n + "_sensor") for n in MOTOR_NAMES]
        for sensor in self.sensors:
            sensor.enable(self.dt)
        self.command(STAND)                              # stand up, then remember this as the start
        self.wait(2.0)
        self.robot.saveState("start")

    def command(self, angles):
        """Send 24 target angles to the motors."""
        for m, a in zip(self.motors, angles):
            m.setPosition(float(a))

    def wait(self, seconds):
        """Step the simulation for `seconds`; exit if Webots is closed."""
        for _ in range(int(seconds * 1000 / self.dt)):
            if self.sup.step(self.dt) == -1:
                raise SystemExit(0)

    def pose(self):
        """(x, y, z, yaw, up_z) of the body."""
        x, y, z = self.robot.getPosition()
        r = self.robot.getOrientation()                  # 3x3 row-major
        return x, y, z, math.atan2(r[3], r[0]), r[8]

    def walk(self, frames, cycles):
        """Restore the start state, get into frame 0, play `cycles` cycles -> measurements (dict).
        Default: from the standing start, move into frame 0 over SETTLE_S. START_POSE: place the robot directly in
        frame 0 with its body at the height that pose implies (lowest foot FOOT_CLEARANCE above the floor), then
        settle. A gait whose foot lift was planned for its own body height (the GA's stride family) only keeps
        that clearance when it starts this way; standing up from a crouch leaves the body lower."""
        self.robot.loadState("start")
        self.robot.resetPhysics()
        if START_POSE:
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
        x, y, yaw = x0, y0, yaw0
        n = len(frames)
        min_z, low, fell, track = math.inf, 0, False, []
        for s in range(int(cycles * PERIOD_S * 1000 / self.dt)):
            phase = s * self.dt / 1000 / PERIOD_S * n
            k, w = int(phase), phase - int(phase)
            self.command(frames[k % n] * (1 - w) + frames[(k + 1) % n] * w)   # between frames: interpolate
            if self.sup.step(self.dt) == -1:
                raise SystemExit(0)
            x, y, z, yaw, up = self.pose()
            track.append((self.robot.getPosition(), self.robot.getOrientation(),
                          [sensor.getValue() for sensor in self.sensors]))
            min_z = min(min_z, z)
            low += z < MIN_BODY_HEIGHT
            if up < 0.5:                                 # tilted past 60 degrees: fallen over
                fell = True
                break
        dx, dy = x - x0, y - y0
        c, s_ = math.cos(yaw0), math.sin(yaw0)           # distances in the start heading's frame
        rot = np.array([t[1] for t in track]).reshape(-1, 3, 3)
        legs = leg_metrics(np.array([t[0] for t in track]), rot, np.array([t[2] for t in track]))
        pitch = -np.arcsin(np.clip(rot[:, 2, 0], -1, 1))    # body x axis below horizontal = nose down (rad)
        rel = np.array([t[0][:2] for t in track]) - (x0, y0)
        path = np.column_stack([rel @ (c, s_), rel @ (-s_, c),       # along / sideways from the start heading,
                                np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0])) - yaw0])  # heading change (rad)
        return {"forward": dx * c + dy * s_, "drift": -dx * s_ + dy * c,
                "turn": (yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi,
                "min_height": min_z, "low_time": low / max(s + 1, 1), "fell": float(fell),
                "lift": float((np.minimum(legs["lift"], LIFT_CAP) * legs["stepping"]).mean() / LIFT_CAP),
                "idle_legs": float((~legs["stepping"]).sum()), "slide": float(legs["slide"].sum()),
                "pitch": float(np.abs(pitch).mean()), "nose_down": float(pitch.mean()), "legs": legs, "path": path}


def report(run, m, cycles):
    """Print the measure line, the path line (straightness, from the body position at the end of each
    cycle, which removes the sway within a step) and one line per leg."""
    legs, path = m.pop("legs"), m.pop("path")
    print(f"measure {run}: " + "  ".join(f"{k} {v:+.3f}" for k, v in m.items()), flush=True)
    per_cycle = path[len(path) // cycles - 1::len(path) // cycles]
    pts = np.vstack([[0, 0, 0], per_cycle])
    length = np.hypot(*np.diff(pts[:, :2], axis=0).T).sum()
    chord = pts[-1, :2] / max(np.hypot(*pts[-1, :2]), 1e-9)
    off_chord = np.abs(pts[:, 0] * chord[1] - pts[:, 1] * chord[0]).max()  # widest gap to the start-end line
    curv = pts[-1, 2] / max(length, 1e-9)                                    # heading change per metre walked
    print(f"path {run}: walked {length:.2f} m  sideways {pts[-1, 1]:+.2f} m (max {np.abs(pts[:, 1]).max():.2f})  "
          f"heading {np.degrees(pts[-1, 2]):+.1f} deg  curvature {np.degrees(curv):+.2f} deg/m  "
          f"radius {abs(1 / curv) if curv else np.inf:.0f} m  bow from straight {off_chord:.2f} m", flush=True)
    for i, leg in enumerate(LEGS):
        print(f"  {leg}: lift {legs['lift'][i]:.3f} m  on floor {legs['touch'][i]:.0%}  "
              f"slide {legs['slide'][i]:.3f} m  stepping {bool(legs['stepping'][i])}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    keys = ("cycles", "period", "start")
    options = dict(a.split("=", 1) for a in args if "=" in a and a.split("=", 1)[0] in keys)
    run = next(a for a in args if a.split("=", 1)[0] not in keys)
    cycles = int(options.get("cycles", 4))
    PERIOD_S = float(options.get("period", PERIOD_S))     # the pace the gait was made for (walk() reads these globals)
    START_POSE = options.get("start") == "pose"
    folder = run if os.path.isabs(run) else os.path.join(ROOT, run)
    walker = Walker()
    try:
        frames = np.loadtxt(os.path.join(folder, "best_gait.csv"), delimiter=",", skiprows=1)
        report(run, walker.walk(frames, cycles), cycles)
        walker.wait(0.5)                                 # let Webots forward the printout before quitting
    finally:
        walker.sup.simulationQuit(0)                     # quit even after an error (webots.py reports it as failed)
