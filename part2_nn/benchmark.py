"""Compares the network's gaits with the GA's gaits in Webots.

For every GA gait we make the network's gait for the same speed and walk both for
4 cycles. Then we also walk the network at the speeds halfway between the GA gaits,
where there is no GA gait at all, to see if it walks at the speed we asked for.

Run  python -m part2_nn.benchmark   (needs Webots, takes a few minutes)
Writes outputs/nn_speed/benchmark.txt.
"""
import os

import numpy as np

from part2_nn.kinematics import forward_kinematics
from part2_nn.predict import gait_for_speed, write_gait
from part2_nn.speed_data import HELD_OUT, RUNS, load_frames
from part2_nn.train_speed import OUT
from part2_nn.webots import CYCLES, save_gait, walk_all


def foot_error_cm(net, ga):
    """How far the network's feet are from the GA's feet (in the body frame), mean and worst, in cm."""
    d = np.linalg.norm(forward_kinematics(net)[..., 3, :] - forward_kinematics(ga)[..., 3, :], axis=-1)
    return 100 * d.mean(), 100 * d.max()


def main():
    """Walk all the gaits in Webots and write the table to benchmark.txt."""
    order = sorted(RUNS, key=RUNS.get)
    # for every GA speed: (gait name, speed, folder of the GA gait, folder of the network's gait)
    pairs = [(run, RUNS[run], save_gait("ga_" + run, load_frames(run)),
              write_gait(RUNS[run], name=f"bench_nn_{RUNS[run]:.6f}")) for run in order]
    v = [RUNS[r] for r in order]
    between = [(a + b) / 2 for a, b in zip(v, v[1:])]     # halfway between two GA speeds
    extra_runs = [(s, write_gait(s, name=f"bench_nn_{s:.6f}")) for s in between]
    walked = walk_all([f for _, _, ga, net in pairs for f in (ga, net)] + [f for _, f in extra_runs])

    def cols(m):
        """The table columns for one walk: distance, sliding, tilt, heading change and legs stepping."""
        if m is None:
            return f"{'walk failed':>38s}"
        return (f"{m['forward']:6.2f}m {m['slide']:6.2f}m {np.degrees(m['pitch']):5.1f}d "
                f"{m['heading_deg']:+6.1f}d {8 - m['idle_legs']:3.0f}/8" + (" FELL" if m["fell"] else ""))

    head = f"{'forward':>7s} {'slide':>7s} {'tilt':>6s} {'heading':>7s} {'legs':>4s}"
    lines = [f"Speed network vs the GA's gaits: feet (a foot-position measure like the GA's), then {CYCLES} cycles "
             "in Webots (self-collision on)", "",
             f"{'GA gait':20s} {'speed':>6s}   {'feet vs GA (cm)':>15s}   GA: {head}   network: {head}   {'net/GA':>6s}"]
    ratios, feet = [], []
    test_feet = test_ratio = None
    for run, speed, ga, net in pairs:
        g, n = walked[ga], walked[net]
        feet.append(foot_error_cm(gait_for_speed(speed), load_frames(run)))
        if run == HELD_OUT:
            test_feet = feet[-1][0]
        # only compare distances when both walks worked and neither fell over
        ok = g is not None and n is not None and g["forward"] > 0 and not g["fell"] and not n["fell"]
        if ok:
            ratios.append(n["forward"] / g["forward"])
            if run == HELD_OUT:
                test_ratio = ratios[-1]
        mark = "  <- test speed, never trained on" if run == HELD_OUT else ""
        lines.append(f"{run:20s} {speed:6.3f}   {feet[-1][0]:6.2f} (max {feet[-1][1]:4.1f})   {cols(g)}   {cols(n)}   "
                     f"{f'{ratios[-1]:6.0%}' if ok else '     -'}{mark}")
    lines += ["", f"feet: network within {np.mean([f[0] for f in feet]):.2f} cm of the GA's feet on average "
                  f"(worst {max(f[1] for f in feet):.1f} cm) over {len(feet)} gaits "
                  f"({len(feet) - 1} trained on; test speed {test_feet:.2f} cm)"]
    if ratios:
        lines += [f"physics: network distance / GA distance: mean {np.mean(ratios):.0%}, "
                  f"range {min(ratios):.0%}-{max(ratios):.0%} over {len(ratios)} gaits"
                  + (f"; test speed {test_ratio:.0%}" if test_ratio is not None else "")]
    # the speeds in between: does the robot really walk at the speed we asked the network for?
    lines += ["", "Halfway between neighbouring GA speeds, where the GA has no gait (requested -> walked, m per cycle):"]
    for s, f in extra_runs:
        m = walked[f]
        walked_s = (f"{m['forward'] / CYCLES:.3f}  ({m['forward'] / CYCLES / s - 1:+.0%})"
                    if m and not m["fell"] else "-")
        lines.append(f"  {s:.3f} -> {walked_s:16s}   {cols(m)}")
    text = "\n".join(lines)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "benchmark.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
