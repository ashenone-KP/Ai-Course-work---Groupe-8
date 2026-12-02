"""Part 1: makes the walking gait with the GA and saves all the results.

Run  python ga-part1-python/run_part1.py          (reference gait with stride 0.44)
     python ga-part1-python/run_part1.py --sweep  (gaits for 10 stride lengths, the data for Part 2)
Results go in ga-part1-python/results/ and the Webots gait goes in "Webots GA/controllers/ga_playback/".
"""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ga import FIRST_SETTINGS, FOLLOW_SETTINGS, LEG_ORDER, SEED, evolve_cycle, pose_fitness, search_pose
from webots_mapping import FRAME_SECONDS, MOTORS, export_webots_gait


# results folder next to this script, so it doesn't matter where the script is run from
RESULTS = Path(__file__).resolve().parent / "results"
# 300 frames per cycle: phase 0, 1/300, ..., 299/300 (phase 1 would be frame 0 again)
PHASE = np.arange(300) / 300
# stride lengths for the sweep, 0.24 to 0.60 in steps of 0.04. The reference gait uses 0.44.
# Above 0.60 the robot didn't walk any faster in Webots, so we stopped there
STRIDES = tuple(round(stride, 2) for stride in np.arange(0.24, 0.601, 0.04))

# The lecturer's spider model (the same one as in plot_spider_pose.m and forward_leg_kinematics2.m).
# The 8 legs are attached around an ellipse and BASE_YAW is the direction each leg points when its
# coxa angle is 0, in the order of ga.LEG_ORDER. Angles are in radians and lengths in model units.
BASE_YAW = np.deg2rad([45, 75, 105, 135, -135, -105, -75, -45])
COXA_PITCH = math.radians(30)
LENGTHS = (1.2, 0.7, 1.0)          # coxa, femur, tibia
ANCHORS = np.column_stack((1.5 * np.cos(BASE_YAW), np.sin(BASE_YAW), np.zeros(8)))
# the standing pose the GA starts from and the joint limits it searches in (the same for every leg).
# These limits are for the simplified model, the real robot's limits are in webots_mapping.py
NEUTRAL = np.tile(np.deg2rad([0, -45, -55]), 8)
LOWER = np.tile(np.deg2rad([-32, -74, -89]), 8)
UPPER = np.tile(np.deg2rad([32, -12, -22]), 8)


def foot_positions(poses):
    """Forward kinematics of the lecturer's model: angles (n, 24) to foot positions (n, 8, 3)."""
    # split every pose into 8 legs of (coxa, femur, tibia). The femur pitch adds onto the coxa
    # pitch and the tibia pitch adds onto the femur pitch
    legs = poses.reshape(-1, 8, 3)
    yaw = BASE_YAW + legs[:, :, 0]
    femur = COXA_PITCH + legs[:, :, 1]
    tibia = femur + legs[:, :, 2]
    coxa_length, femur_length, tibia_length = LENGTHS
    # horizontal reach (cos) and height (sin) of the 3 segments added up, then the reach is
    # split into x and y with the leg's yaw and added to where the leg is attached
    reach = coxa_length * math.cos(COXA_PITCH) + femur_length * np.cos(femur) + tibia_length * np.cos(tibia)
    height = coxa_length * math.sin(COXA_PITCH) + femur_length * np.sin(femur) + tibia_length * np.sin(tibia)
    return ANCHORS + np.stack((reach * np.cos(yaw), reach * np.sin(yaw), height), axis=2)


def leg_joints(leg, angles):
    """The 4 points of one leg (attachment, two joints and the foot), for drawing the pose."""
    yaw = BASE_YAW[leg] + angles[0]
    femur = COXA_PITCH + angles[1]
    pitches = (COXA_PITCH, femur, femur + angles[2])
    points = [ANCHORS[leg]]
    # go along the 3 segments one after the other. The last point should be the same foot
    # position the fitness function uses (this is one of the checks in check_gait)
    for length, pitch in zip(LENGTHS, pitches):
        reach = length * math.cos(pitch)
        direction = [reach * math.cos(yaw), reach * math.sin(yaw), length * math.sin(pitch)]
        points.append(points[-1] + direction)
    return np.asarray(points)


def walking_targets(neutral_feet, stride=0.44):
    """Where every foot should be in each of the 300 frames, and whether it is on the ground."""
    # Two groups of 4 legs (an alternating tetrapod gait). Each foot is on the ground for 60% of
    # the cycle (duty factor 0.6), so for a short time both groups are down together, which keeps
    # the robot stable. The stride sets the walking speed. Stride and lift are in model units.
    height, duty = 0.20, 0.60
    targets = np.zeros((len(PHASE), 8, 3))
    stance = np.zeros((len(PHASE), 8), dtype=bool)
    for frame, phase in enumerate(PHASE):
        for leg, neutral_foot in enumerate(neutral_feet):
            # every second leg is half a cycle behind, that makes the two groups
            leg_phase = (phase + 0.5 * (leg % 2)) % 1
            if leg_phase < duty:
                # stance: the foot is on the floor and moves backwards (relative to the body)
                # at a constant speed, which pushes the body forwards
                x = stride * (0.5 - leg_phase / duty)
                z = 0
                stance[frame, leg] = True
            else:
                # swing: the foot goes from the back to the front. The cos makes it start and stop
                # smoothly and the sin^2 lifts it up to `height` in the middle of the swing
                swing = (leg_phase - duty) / (1 - duty)
                x = -0.5 * stride * math.cos(math.pi * swing)
                z = height * math.sin(math.pi * swing) ** 2
            # the foot only moves in x and z, y stays at the neutral position
            targets[frame, leg] = neutral_foot + [x, 0, z]
    return targets, stance


def compare_operators(targets, floor):
    """Run the first search 3 ways: the full GA, without mutation and without crossover."""
    # Everything else is the same (seed, starting pose and number of evaluations), so only the
    # operator changes. Result: the full GA got the best fitness in all 15 trials. Without
    # mutation it was clearly the worst, because it can only reshuffle the angles that were in
    # the starting population (see results/operator_comparison.png).
    variants = (FIRST_SETTINGS, dict(FIRST_SETTINGS, mutation_rate=0),
                dict(FIRST_SETTINGS, crossover_rate=0))
    # population x (generations + 1) because the starting population is evaluated too
    budget = FIRST_SETTINGS["population"] * (FIRST_SETTINGS["generations"] + 1)
    rows = []
    # 3 frames x 5 seeds = 15 matched trials
    for frame in (0, 75, 150):
        for seed in range(SEED + 501, SEED + 506):
            initial_scores = []
            final_scores = []
            for settings in variants:
                _, history = search_pose(
                    targets[frame], NEUTRAL, foot_positions, (LOWER, UPPER), floor,
                    settings, seed,
                )
                initial_scores.append(history[0, 0])
                final_scores.append(history[-1, 0])
            # with the same seed all 3 versions have to start from the same population
            if initial_scores.count(initial_scores[0]) != len(variants):
                raise ValueError("The operator comparisons must start with the same fitness.")
            rows.append([PHASE[frame], seed, budget, initial_scores[0]] + final_scores)
    return rows


def write_csv(filename, columns, rows):
    """Write a CSV in the results folder with one header row."""
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def check_gait(angles, feet, targets, stance, floor, history, seam_before):
    """Check the finished gait before it is saved. Stops with an error if a check fails."""
    foot_error = np.linalg.norm(feet - targets, axis=2)            # distance from each foot to its target
    # biggest joint jump (degrees) across the loop from frame 299 to frame 0, and between
    # any two frames next to each other
    seam = np.degrees(np.abs(angles[-1] - angles[0])).max()
    step = np.degrees(np.abs(np.diff(angles, axis=0))).max()
    floor_depth = max(0.0, floor - feet[:, :, 2].min())
    plotted_feet = [leg_joints(leg, angles[75, 3 * leg:3 * leg + 3])[-1] for leg in range(8)]
    # our own limits for a usable gait (feet in model units, joint jumps in degrees).
    # The stance check is about the planned gait, the real walking is tested in Webots
    checks = {
        "300 finite 24-angle poses": angles.shape == (300, 24) and np.isfinite(angles).all(),
        "Joint limits": np.all(angles >= LOWER) and np.all(angles <= UPPER),
        "Plotted legs match the fitness model": np.allclose(plotted_feet, feet[75], atol=1e-10),
        "Foot tracking": foot_error.mean() < 0.008 and foot_error.max() < 0.04,
        "Floor clearance": floor_depth < 0.005,
        "At least four planned stance feet": np.all(stance.sum(axis=1) >= 4),
        # the last part checks that refine_cycle_join never made the loop jump bigger
        "Cycle continuity": seam < 2 and step < 3.5 and seam <= seam_before + 1e-12,
        # elitism means the best fitness should never go down from one generation to the next
        "Best fitness rises and elitism preserves it":
            history[-1, 0] > history[0, 0] and np.all(np.diff(history[:, 0]) >= -1e-12),
    }
    for name, passed in checks.items():
        if not passed:
            raise ValueError(f"Gait check failed: {name}")
    metrics = {
        "mean_foot_error": float(foot_error.mean()),
        "max_foot_error": float(foot_error.max()),
        "max_floor_depth": float(floor_depth),
        "min_planned_stance_legs": int(stance.sum(axis=1).min()),
        "max_step_degrees": float(max(step, seam)),
        "seam_step_degrees_before_refinement": seam_before,
        "seam_step_degrees": float(seam),
    }
    return metrics, list(checks)


def save_plots(history, comparison, angles, stance):
    """Save the convergence plot, the operator comparison and a picture of one pose."""
    # convergence of the first (big) search: best and average fitness of each generation
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(history[:, 0], label="Best")
    ax.plot(history[:, 1], label="Average")
    ax.set(xlabel="Generation", ylabel="Fitness (higher is better)",
           title="GA fitness during the initial pose search")
    ax.legend()
    fig.savefig(RESULTS / "ga_evaluation.png", dpi=150)
    plt.close(fig)

    # the last 3 columns are the final fitness of the 3 versions. 1 is perfect, so we plot
    # 1 - fitness (the gap that is left) and a shorter bar is better
    final_fitness = np.asarray(comparison)[:, -3:]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.bar(["Full GA", "No mutation", "No crossover"], (1 - final_fitness).mean(axis=0))
    ax.set(ylabel="Mean gap to ideal fitness (lower is better)",
           title="GA operator comparison across 15 matched trials")
    fig.savefig(RESULTS / "operator_comparison.png", dpi=150)
    plt.close(fig)

    # 3D picture of frame 75, legs on the ground in blue and legs in the air in orange
    fig = plt.figure(figsize=(8, 5), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    frame = 75
    outline = np.linspace(0, 2 * np.pi, 100)
    ax.plot(1.5 * np.cos(outline), np.sin(outline), np.zeros(100), color="black")
    for leg, pose in enumerate(angles[frame].reshape(8, 3)):
        points = leg_joints(leg, pose)
        color = "tab:blue" if stance[frame, leg] else "tab:orange"
        ax.plot(points[:, 0], points[:, 1], points[:, 2], color=color, marker="o")
    ax.set(xlabel="X (forward)", ylabel="Y", zlabel="Z (height)", zlim=(-1, 1),
           title="Pose at frame 75, phase 0.25 (blue standing, orange swinging)")
    ax.set_box_aspect((7.7, 7, 3.2))
    fig.savefig(RESULTS / "gait_pose.png", dpi=150)
    plt.close(fig)


def save_frame_plot(angles, feet, targets, stance, floor):
    """Plot the fitness and foot error of the pose the GA kept for every frame of the gait."""
    # fitness is worked out the same way as in the search (against the previous frame's pose)
    fitness = np.array([pose_fitness(angles[[frame]], targets[frame], angles[frame - 1],
                                     foot_positions, floor, 0.003)[0] for frame in range(len(angles))])
    foot_error = np.linalg.norm(feet - targets, axis=2)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    # every fitness is very close to 1, so we plot the gap to 1 on a log scale
    top.semilogy(1 - fitness)
    top.set(ylabel="1 - fitness (lower is better)",
            title="Every frame of the gait: the GA's chosen pose")
    bottom.plot(foot_error.mean(axis=1), label="Mean over the 8 feet")
    bottom.plot(foot_error.max(axis=1), label="Worst foot")
    # grey where L1's group is in the air, to show the step cycle
    bottom.fill_between(np.arange(len(angles)), 0, foot_error.max(), where=~stance[:, 0],
                        color="grey", alpha=0.15, label="L1's group swinging")
    bottom.set(xlabel="Frame", ylabel="Foot error (model units)")
    bottom.legend()
    fig.savefig(RESULTS / "frame_errors.png", dpi=150)
    plt.close(fig)


def main():
    """Plan the foot targets, run the GA, check the gait, compare the operators,
    convert the gait for Webots and save everything."""
    RESULTS.mkdir(exist_ok=True)
    neutral_feet = foot_positions(np.array([NEUTRAL]))[0]
    targets, stance = walking_targets(neutral_feet)
    print("Evolving 300 poses for the coursework model...", flush=True)
    angles, history, seam_before = evolve_cycle(
        targets, NEUTRAL, foot_positions, (LOWER, UPPER), FOLLOW_SETTINGS, FIRST_SETTINGS, SEED
    )
    feet = foot_positions(angles)
    floor = neutral_feet[0, 2]
    metrics, checks = check_gait(angles, feet, targets, stance, floor, history, seam_before)
    comparison = compare_operators(targets, floor)
    print("Mapping the gait to the Webots robot...", flush=True)
    # webots_mapping gets how far each foot moves from its standing position, it adds that
    # (scaled to metres) to the robot's own standing feet
    metrics.update(export_webots_gait(PHASE, feet - neutral_feet)[1])

    # the angle table for the lecturer's model, with column names leg_joint
    joints = [f"{leg}_{joint}" for leg in LEG_ORDER for joint in ("coxa", "femur", "tibia")]
    write_csv("gait_angles_rad.csv", ["Phase"] + joints, np.column_stack((PHASE, angles)))
    write_csv("gait_metrics.csv", metrics.keys(), [metrics.values()])
    write_csv("operator_comparison.csv",
              ["Phase", "Seed", "EvaluationsPerMethod", "InitialFitness",
               "FullGA", "NoMutation", "NoCrossover"], comparison)
    checks += ["Matched operator trials", "Webots motor limits, command speed and tracking"]
    write_csv("test_report.csv", ["Check", "Status"], [(name, "PASS") for name in checks])
    save_plots(history, comparison, angles, stance)
    save_frame_plot(angles, feet, targets, stance, floor)
    print(f"{len(checks)} checks passed. Results saved in {RESULTS}.")


def gait_for_stride(stride):
    """Make and check the Webots gait for one stride length (used by the sweep)."""
    neutral_feet = foot_positions(np.array([NEUTRAL]))[0]
    targets, stance = walking_targets(neutral_feet, stride)
    angles, history, seam_before = evolve_cycle(
        targets, NEUTRAL, foot_positions, (LOWER, UPPER), FOLLOW_SETTINGS, FIRST_SETTINGS, SEED
    )
    feet = foot_positions(angles)
    try:
        check_gait(angles, feet, targets, stance, neutral_feet[0, 2], history, seam_before)
        mapped, metrics = export_webots_gait(PHASE, feet - neutral_feet, folder=None)
    except ValueError as error:          # a stride that fails a check is left out of the sweep
        return stride, None, str(error)
    return stride, mapped, metrics


def run_stride_sweep():
    """Make the gaits for all the strides and save the ones that pass, in the format Part 2 reads."""
    output_dir = RESULTS / "stride_family"
    output_dir.mkdir(parents=True, exist_ok=True)
    # every stride is a separate GA run, so we run them at the same time on different cores
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(gait_for_stride, STRIDES))

    for stride, mapped, result in results:
        path = output_dir / f"stride_{stride:.2f}.csv"
        if mapped is None:
            path.unlink(missing_ok=True)  # delete an old file for this stride so it isn't used by mistake
            print(f"stride {stride:.2f}: left out ({result})")
            continue
        print(f"stride {stride:.2f}: kept, worst foot error {result['webots_max_foot_error_m'] * 100:.2f} cm, "
              f"peak joint speed {result['max_motor_speed_rad_s']:.2f} rad/s")
        write_csv(path.relative_to(RESULTS), MOTORS, mapped)

    # how Webots has to play these gaits: 300 frames x 16 ms = 4.8 s per cycle, starting in the first pose
    cycle = {"period_s": len(PHASE) * FRAME_SECONDS, "start": "pose"}
    (output_dir / "cycle.json").write_text(json.dumps(cycle) + "\n", encoding="utf-8")
    print(f"saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="generate the ten-stride gait sweep")
    if parser.parse_args().sweep:
        run_stride_sweep()
    else:
        main()
