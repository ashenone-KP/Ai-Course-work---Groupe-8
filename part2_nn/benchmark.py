"""Benchmark the network-controlled gaits against the raw GA gaits, in Webots (run after train_speed).

    cd "Group 8 - Course Work"
    python -m part2_nn.benchmark

The module's Moodle assessment page lists "benchmarking the NN-controlled gait against the raw GA-generated baseline".
For every GA gait in data/ga_gaits/ the speed network is asked for a gait at that gait's measured speed;
the two are compared on two measures:
1. Foot position, a measure like the GA's: the GA scores its poses mainly by how closely the feet follow its
   planned walking pattern, so the network is scored on how far its feet are from the GA's feet, frame by
   frame (forward kinematics, body frame, mean and worst over the cycle, in cm). No physics needed.
2. Physics: both are walked 4 cycles in Webots (self-collision on) and compared on distance, foot sliding,
   body tilt, heading change, and whether all 8 legs step. measure_speeds already checked the GA's gaits
   this way before training, so both parts are judged in the same physics.
The test speed (never trained on) is marked and reported separately in the summary. A walk that fell is
marked FELL and left out of the averages (its distance is only up to the fall).
Then it asks the network for the speed halfway between each pair of neighbouring GA gaits, where the GA has
no gait at all: this is what the network adds over the GA's fixed set of gaits.
Writes outputs/nn_speed/benchmark.txt; the network gaits are in outputs/bench_nn_<speed>/ (their own names, so a
gait made by hand with predict can't clash with them).
"""
import os

import numpy as np

from part2_nn import nn
from part2_nn.kinematics import forward_kinematics
from part2_nn.webots import CYCLES, save_gait, walk_all
from part2_nn.predict import gait_for_speed, write_gait
from part2_nn.speed_data import DATASET_ID, RUNS, load_frames
from part2_nn.train_speed import MODEL_PATH, OUT


def foot_error_cm(net, ga):
    """Distance between the network's and the GA's feet, every frame and leg (body frame) -> (mean, worst) in cm."""
    d = np.linalg.norm(forward_kinematics(net)[..., 3, :] - forward_kinematics(ga)[..., 3, :], axis=-1)
    return 100 * d.mean(), 100 * d.max()


def main():
    """Walk every GA gait and the network's gait at the same speed, then the in-between speeds; write benchmark.txt."""
    _, extra = nn.load(MODEL_PATH)
    held_out = str(extra["held_out"])
    if str(extra.get("dataset")) != DATASET_ID:          # gaits, speeds or cycle.json changed since training
        raise SystemExit("the model was trained on a different version of data/ga_gaits/ (gaits or measured speeds): "
                         "run python -m part2_nn.train_speed first")
    order = sorted(RUNS, key=RUNS.get)
    pairs = [(run, RUNS[run], save_gait("ga_" + run, load_frames(run)),
              write_gait(RUNS[run], name=f"bench_nn_{RUNS[run]:.6f}")) for run in order]
    v = [RUNS[r] for r in order]
    between = [(a + b) / 2 for a, b in zip(v, v[1:])]     # halfway between neighbours: never on a GA speed
    extra_runs = [(s, write_gait(s, name=f"bench_nn_{s:.6f}")) for s in between]
    walked = walk_all([f for _, _, ga, net in pairs for f in (ga, net)] + [f for _, f in extra_runs])

    def cols(m):
        """One walk's distance, sliding, mean tilt, heading change and legs stepping, as table columns."""
        if m is None:
            return f"{'walk failed':>38s}"
        return (f"{m['forward']:6.2f}m {m.get('slide', np.nan):6.2f}m {np.degrees(m.get('pitch', np.nan)):5.1f}d "
                f"{m['heading_deg']:+6.1f}d {8 - m.get('idle_legs', np.nan):3.0f}/8" + (" FELL" if m.get("fell") else ""))

    head = f"{'forward':>7s} {'slide':>7s} {'tilt':>6s} {'heading':>7s} {'legs':>4s}"
    lines = [f"Speed network vs the GA's gaits: feet (a foot-position measure like the GA's), then {CYCLES} cycles "
             "in Webots (self-collision on)", "",
             f"{'GA gait':20s} {'speed':>6s}   {'feet vs GA (cm)':>15s}   GA: {head}   network: {head}   {'net/GA':>6s}"]
    ratios, feet = [], []
    test_feet = test_ratio = None
    for run, speed, ga, net in pairs:
        g, n = walked[ga], walked[net]
        feet.append(foot_error_cm(gait_for_speed(speed), load_frames(run)))
        if run == held_out:
            test_feet = feet[-1][0]
        ok = g is not None and n is not None and g["forward"] > 0 and not g.get("fell") and not n.get("fell")
        if ok:
            ratios.append(n["forward"] / g["forward"])
            if run == held_out:
                test_ratio = ratios[-1]
        mark = "  <- test speed, never trained on" if run == held_out else ""
        lines.append(f"{run:20s} {speed:6.3f}   {feet[-1][0]:6.2f} (max {feet[-1][1]:4.1f})   {cols(g)}   {cols(n)}   "
                     f"{f'{ratios[-1]:6.0%}' if ok else '     -'}{mark}")
    lines += ["", f"feet: network within {np.mean([f[0] for f in feet]):.2f} cm of the GA's feet on average "
                  f"(worst {max(f[1] for f in feet):.1f} cm) over {len(feet)} gaits "
                  f"({len(feet) - 1} trained on; test speed {test_feet:.2f} cm)"]
    if ratios:
        lines += [f"physics: network distance / GA distance: mean {np.mean(ratios):.0%}, "
                  f"range {min(ratios):.0%}-{max(ratios):.0%} over {len(ratios)} gaits"
                  + (f"; test speed {test_ratio:.0%}" if test_ratio is not None else "")]
    lines += ["", "Halfway between neighbouring GA speeds, where the GA has no gait (requested -> walked, m per cycle):"]
    for s, f in extra_runs:
        m = walked[f]
        walked_s = (f"{m['forward'] / CYCLES:.3f}  ({m['forward'] / CYCLES / s - 1:+.0%})"
                    if m and not m.get("fell") else "-")
        lines.append(f"  {s:.3f} -> {walked_s:16s}   {cols(m)}")
    text = "\n".join(lines)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "benchmark.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
