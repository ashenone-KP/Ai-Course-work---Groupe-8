"""Moves the GA gait from the lecturer's model onto the Webots robot.

The Webots robot has different leg lengths, joint axes and limits, so the angles can't just
be copied over. Instead we take how each foot moves around its standing position, scale it
to metres, and run the same GA again with the robot's own kinematics to get its angles.
"""

import json
from pathlib import Path

import numpy as np

from ga import FIRST_SETTINGS, FOLLOW_SETTINGS, LEG_ORDER, SEED, evolve_cycle


# the ga_playback controller reads its files from its own folder, so we save them there
CONTROLLER = Path(__file__).resolve().parent / "Webots GA" / "controllers" / "ga_playback"
# +1 for the left legs and -1 for the right legs (the two sides are mirror images).
# HIP_X is how far forward each hip is, in the same leg order as the chromosome
SIDE = np.array([1, 1, 1, 1, -1, -1, -1, -1])
HIP_X = np.array([0.4875, 0.1625, -0.1625, -0.4875, -0.4875, -0.1625, 0.1625, 0.4875])
# 1 model unit of foot movement becomes 0.42 m on the robot
METRES_PER_MODEL_UNIT = 0.42
# one gait frame lasts two 8 ms physics steps
FRAME_SECONDS = 0.016
MOTOR_SPEED_LIMIT = 1.9     # rad/s, a bit under the motors' maximum of 2.0 so they can keep up
# the motor names in Webots, in the same order as the chromosome
MOTORS = [f"{leg}_{joint}_joint" for leg in LEG_ORDER for joint in ("hip", "thigh", "knee")]


def foot_positions(poses):
    """Forward kinematics of the Webots robot, using the hip positions and axes from SpiderOctopod.proto."""
    # hip, thigh and knee angles, each of shape (poses, 8 legs)
    hip, thigh, knee = poses.reshape(-1, 8, 3).transpose(2, 0, 1)
    # first work out the foot in the leg's own y-z plane (the knee angle adds onto the thigh
    # angle), then turn it by the 45 degree roll the legs are mounted with (opposite on each side)
    roll = SIDE * 0.785400
    y0 = SIDE * (0.5 + 0.6 * np.cos(thigh)) + 0.7 * np.sin(thigh + knee)
    z0 = SIDE * 0.6 * np.sin(thigh) - 0.7 * np.cos(thigh + knee)
    y = y0 * np.cos(roll) - z0 * np.sin(roll)
    z = y0 * np.sin(roll) + z0 * np.cos(roll)

    # the hip turns around a tilted axis (the numbers are from the proto file). We rotate the
    # foot around that axis with Rodrigues' formula: the part along the axis stays the same
    axis_length = np.hypot(0.707108, 0.707105)
    axis_y = -SIDE * 0.707108 / axis_length
    axis_z = 0.707105 / axis_length
    sine = np.sin(hip)
    cosine = np.cos(hip)
    projection = (y * axis_y + z * axis_z) * (1 - cosine)
    # rotated foot plus the position of the hip on the body, gives (poses, 8, 3)
    return np.stack((
        HIP_X + sine * (axis_y * z - axis_z * y),
        0.20 * SIDE + y * cosine + projection * axis_y,
        z * cosine + projection * axis_z,
    ), axis=2)


def export_webots_gait(phase, foot_displacements, folder=CONTROLLER):
    """Find the robot's joint angles for the gait and check them. Returns (angles, metrics).
    With folder=None nothing is saved (the sweep saves its own gaits in results/stride_family)."""
    # standing pose of the Webots robot (right legs mirrored) and its motor limits
    neutral = np.column_stack((np.zeros(8), -1.07 * SIDE, 0.58 * SIDE)).ravel()
    lower = np.tile([-1.5708, -1.5708, -2.0], 8)
    upper = np.tile([1.5708, 1.5708, 1.0], 8)
    neutral_feet = foot_positions(np.array([neutral]))[0]
    # target for each foot = the robot's standing foot + the model's foot movement in metres
    targets = neutral_feet + METRES_PER_MODEL_UNIT * foot_displacements

    # the same GA as before, but with smaller mutations and starting spread because the
    # robot's frames are very close together and the motors have a speed limit
    follow = dict(FOLLOW_SETTINGS, generations=110, mutation_size=0.0035, start_spread=0.006)
    first = dict(FIRST_SETTINGS, mutation_size=0.012)
    angles, _, _ = evolve_cycle(
        targets, neutral, foot_positions, (lower, upper), follow, first, SEED + 1000
    )

    # checks: worst foot error in metres and fastest joint speed in rad/s. The jump from the
    # last frame back to the first counts as well because the controller loops the gait
    feet = foot_positions(angles)
    tracking_error = np.linalg.norm(feet - targets, axis=2)
    max_step = max(np.abs(np.diff(angles, axis=0)).max(), np.abs(angles[-1] - angles[0]).max())
    max_speed = max_step / FRAME_SECONDS
    if not np.isfinite(angles).all() or np.any(angles < lower) or np.any(angles > upper):
        raise ValueError("Webots motor angles must be finite and within the robot's limits.")
    if tracking_error.max() >= 0.025 or max_speed >= MOTOR_SPEED_LIMIT:
        raise ValueError(f"The Webots gait exceeds the tracking or motor speed limit (worst foot error "
                         f"{tracking_error.max():.4f} m, limit 0.025; peak speed {max_speed:.2f} rad/s, "
                         f"limit {MOTOR_SPEED_LIMIT}).")

    if folder is not None:
        # one row per frame: the phase and then the 24 motor angles in radians
        np.savetxt(folder / "gait_webots_rad.csv", np.column_stack((phase, angles)),
                   fmt="%.17g", delimiter=",", header=",".join(["Phase"] + MOTORS), comments="")
        # body height to start at: the lowest foot in frame 0 plus 14 mm, so the feet drop
        # onto the floor when the physics starts
        metadata = {
            "sample_seconds": FRAME_SECONDS,
            "initial_body_height_m": float(-feet[0, :, 2].min() + 0.014),
        }
        (folder / "retarget_metrics.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    # these numbers go into results/gait_metrics.csv
    return angles, {
        "webots_max_foot_error_m": float(tracking_error.max()),
        "max_motor_speed_rad_s": float(max_speed),
    }
