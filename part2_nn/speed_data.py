"""Build training samples from the measured GA gaits.

Each frame pairs sine and cosine of phase and normalized speed with 24
joint angles scaled using motor limits. The phase wraps smoothly at the
cycle join. Holding out whole gaits tests predictions at unseen speeds.
"""
import hashlib
import json
import os

import numpy as np

from part2_nn.kinematics import FRAMES, MOTOR_HI, MOTOR_LO

from part2_nn.measure_speeds import GA_DIR, MIN_GAITS, ROOT, SPEEDS, check, gait_id, read_cycle


def _load_speeds():
    """Load measured speeds and check that the gaits and cycle settings match."""
    remeasure = "Run python -m part2_nn.measure_speeds."
    if not os.path.exists(SPEEDS):
        raise SystemExit(f"Missing {SPEEDS}. {remeasure}")
    with open(SPEEDS) as fh:
        saved = json.load(fh)
    if "gait_ids" not in saved:
        raise SystemExit(f"{SPEEDS} lacks gait fingerprints. {remeasure}")
    runs = saved["speeds"]
    csvs = {f[:-4] for f in os.listdir(GA_DIR) if f.endswith(".csv")}
    missing = sorted(set(runs) - csvs)
    if missing:
        raise SystemExit(f"Missing gait CSVs for {', '.join(missing)}. {remeasure}")
    changed = [r for r in runs if gait_id(check(os.path.join(GA_DIR, r + ".csv"))) != saved["gait_ids"].get(r)]
    if changed:
        raise SystemExit(f"Changed gait CSVs for {', '.join(changed)}. {remeasure}")
    if saved["cycle"] != read_cycle():
        raise SystemExit(f"cycle.json changed. {remeasure}")
    unused = sorted(csvs - set(runs))
    if unused:                                       # Failed walks have no measured speed label.
        print(f"No speed labels for {', '.join(unused)}. Remeasure to include them.", flush=True)
    # Sorting keys keeps the dataset ID stable when JSON fields are reordered.
    return runs, hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()[:16]


def choose_splits(runs):
    """-> (test gait, validation gaits), chosen from whatever gaits there are, never by hand:
    test = the median speed (inside the family, so it tests interpolation, not extrapolation beyond the
    fastest or slowest gait); validation = 3 inner speeds spread over the range (leave-one-speed-out folds;
    the slowest and fastest stay in training so every validation speed lies between training speeds)."""
    order = sorted(runs, key=runs.get)
    test = order[len(order) // 2]
    inner = [r for r in order[1:-1] if r != test]
    if not inner:
        raise SystemExit(f"the speed network needs at least 4 gaits at different speeds ({MIN_GAITS} or more recommended)")
    folds = tuple(chunk[0] for chunk in np.array_split(np.array(inner, dtype=object), min(3, len(inner))))
    return test, folds


RUNS, DATASET_ID = _load_speeds()
HELD_OUT, FOLDS = choose_splits(RUNS)    # with the 8 stride gaits: stride_0.40 (0.252) and 0.28 / 0.36 / 0.48
MID = (MOTOR_HI + MOTOR_LO) / 2         # centre of each motor's range
HALF = 1.1 * (MOTOR_HI - MOTOR_LO) / 2  # half the range, +10% margin


def load_frames(run):
    """data/ga_gaits/<run>.csv (header of motor names + 300 rows) -> (300, 24) radians."""
    return np.loadtxt(os.path.join(GA_DIR, run + ".csv"), delimiter=",", skiprows=1)


def scale(angles):
    """Motor angles -> network targets in [-1/1.1, 1/1.1] (each joint by its own range, so no joint dominates)."""
    return (np.asarray(angles) - MID) / HALF


def unscale(y):
    """Network output -> motor angles, clipped to the motor limits."""
    return np.clip(MID + HALF * np.asarray(y), MOTOR_LO, MOTOR_HI)


def inputs(speed, speed_mean, speed_std, n=FRAMES):
    """One cycle of network inputs (n, 3) for a speed in metres per cycle."""
    phase = 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.sin(phase), np.cos(phase), np.full(n, (speed - speed_mean) / speed_std)])


def neighbours(run, exclude=()):
    """The nearest slower and faster gaits to `run` (leaving out `exclude`), for the blend baseline."""
    others = sorted((r for r in RUNS if r != run and r not in exclude), key=RUNS.get)
    lower = [r for r in others if RUNS[r] < RUNS[run]]
    upper = [r for r in others if RUNS[r] > RUNS[run]]
    return lower[-1], upper[0]


def blend(run, exclude=()):
    """No-learning baseline: `run`'s gait guessed by mixing its two neighbouring gaits linearly by speed
    -> (300, 24) radians. What the network has to beat. `exclude`: gaits the blend may not use (to score it
    on a validation speed with only that fold's training gaits, as the network is scored)."""
    lo, hi = neighbours(run, exclude)
    w = (RUNS[run] - RUNS[lo]) / (RUNS[hi] - RUNS[lo])
    return (1 - w) * load_frames(lo) + w * load_frames(hi)


def build(held_out=HELD_OUT, val_run=None, val_frac=0.15, seed=0):
    """-> dict with X/Y for train, val, test, the speed normalisation and the run names.
    val_run: a speed to hold out for validation; None = a random val_frac of the training frames.
    val_frac=0 (the final model): train on every frame; the "validation" set is then the training set,
    only so the loss curve can be drawn."""
    non_test = [r for r in RUNS if r != held_out]
    speeds = np.array([RUNS[r] for r in non_test])
    mean, std = float(speeds.mean()), float(speeds.std())
    train_runs = [r for r in non_test if r != val_run]
    X = np.vstack([inputs(RUNS[r], mean, std) for r in train_runs])
    Y = np.vstack([scale(load_frames(r)) for r in train_runs])
    if val_run is None:
        idx = np.random.default_rng(seed).permutation(len(X))
        n_val = int(val_frac * len(X))
        val, tr = idx[:n_val], idx[n_val:]
        X_val, Y_val, X, Y = (X[val], Y[val], X[tr], Y[tr]) if n_val else (X, Y, X, Y)
    else:
        X_val, Y_val = inputs(RUNS[val_run], mean, std), scale(load_frames(val_run))
    return {"X_train": X, "Y_train": Y, "X_val": X_val, "Y_val": Y_val,
            "X_test": inputs(RUNS[held_out], mean, std), "Y_test": scale(load_frames(held_out)),
            "speed_mean": mean, "speed_std": std, "train_runs": train_runs, "held_out": held_out}


if __name__ == "__main__":
    d = build()
    assert d["X_train"].shape[1] == 3 and d["Y_train"].shape[1] == 24
    assert len(d["X_train"]) + len(d["X_val"]) == (len(RUNS) - 1) * FRAMES and d["X_test"].shape == (FRAMES, 3)
    assert np.abs(d["Y_train"]).max() <= 1 / 1.1 + 1e-6                     # targets inside tanh's range (+ rounding)
    f = load_frames(FOLDS[0])
    assert np.allclose(unscale(scale(f)), f)                                  # scaling round trip
    assert not np.any(np.isclose(d["X_train"][:, 2], d["X_test"][0, 2]))      # held-out speed never in training
    f2 = build(val_run=FOLDS[0])
    assert len(f2["X_train"]) == (len(RUNS) - 2) * FRAMES and np.isclose(f2["X_val"][0, 2], (RUNS[FOLDS[0]] - d["speed_mean"]) / d["speed_std"])
    assert len(build(val_frac=0)["X_train"]) == (len(RUNS) - 1) * FRAMES     # final model: every training frame
    # the fold baseline never blends with the test gait; the default blend is unchanged by `exclude`
    assert all(HELD_OUT not in neighbours(f, (HELD_OUT,)) for f in FOLDS)
    assert neighbours(FOLDS[0]) == neighbours(FOLDS[0], ())
    # the splits must also work for a different GA's gait set (4 is the minimum, 6+ recommended)
    assert choose_splits({"a": .05, "b": .10, "c": .15, "d": .20}) == ("c", ("b",))
    assert choose_splits({k: v for k, v in zip("abcdef", (.05, .1, .15, .2, .25, .3))}) == ("d", ("b", "c", "e"))
    print(f"speed_data self-check passed: {len(d['X_train'])} train, {len(d['X_val'])} val, "
          f"{len(d['X_test'])} test frames; train speeds {[round(RUNS[r], 3) for r in d['train_runs']]}, "
          f"held out {d['held_out']} = {RUNS[d['held_out']]:.3f} m/cycle")
