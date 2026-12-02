"""Part 1: the genetic algorithm.

A chromosome is one pose of the spider: 24 joint angles in radians, 3 per leg
(coxa, femur, tibia) in the leg order below. The GA is run once for every frame
of the walk to find the angles that put the 8 feet on their target positions.
"""

import numpy as np


# order of the legs in the chromosome (3 genes per leg), same as the lecturer's model
LEG_ORDER = ("L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1")
# fixed seed so we get exactly the same gait every time we run it
SEED = 33174

# GA settings for every frame after the first one. The previous frame's pose is already
# close to the answer, so a smaller population and fewer generations are enough.
FOLLOW_SETTINGS = {
    "population": 89,
    "generations": 95,
    # chance that a pair of parents is crossed over (the lecture says 60-70% is typical)
    "crossover_rate": 0.65,
    # chance that each gene is mutated, so about 2 of the 24 genes per child (24 x 0.08)
    "mutation_rate": 0.08,
    # biggest mutation as a fraction of the joint's range (0.6%). Small, because the
    # pose only has to move a little from the last frame
    "mutation_size": 0.006,
    # how far the starting population is spread around the previous pose (0.8% of the range)
    "start_spread": 0.008,
}
# The first frame starts from the standing pose, which is far from the answer, so it gets a
# bigger population, more generations, bigger mutations and a wider starting spread.
FIRST_SETTINGS = dict(
    FOLLOW_SETTINGS, population=121, generations=260, mutation_size=0.024, start_spread=0.075
)


def pose_fitness(poses, target, previous_pose, foot_positions, floor, continuity_weight):
    """Fitness of every pose in the population (higher is better, 1 would be perfect)."""
    feet = foot_positions(poses)                     # shape (candidates, 8 feet, xyz)
    foot_error = feet - target
    # main part: squared distance from each foot to its target, averaged over the 8 feet
    tracking_error = np.mean(np.sum(foot_error ** 2, axis=2), axis=1)
    # penalty for feet going through the floor (0 if the foot is above it). Squared so a
    # foot that is deeper in the floor counts a lot more
    below_floor = np.maximum(floor - feet[:, :, 2], 0)
    floor_error = np.mean(below_floor ** 2, axis=1)
    # small penalty for moving the joints away from the last frame's pose. Different angles
    # can give almost the same foot position, and this makes the GA pick the one closest to
    # the last pose so the walk is smooth and doesn't jump between solutions
    joint_change = np.mean((poses - previous_pose) ** 2, axis=1)
    # weights: tracking the feet matters most, a foot in the floor gets x5 because that is worse
    # than a small tracking error, and the continuity weight is small (0.003) so it mostly just
    # decides between poses that track the feet equally well
    total_error = tracking_error + 5 * floor_error + continuity_weight * joint_change
    # turn the error (smaller is better) into a fitness (bigger is better), 0 error gives 1
    return 1 / (1 + total_error)


def next_population(population, fitness, best, limits, settings, rng):
    """Make the next generation with tournament selection, crossover, mutation and elitism."""
    lower, upper = limits
    count, joint_count = population.shape
    # parents come in pairs, so use an even number (one place is kept for the elite)
    parent_count = 2 * (count // 2)
    first_choices = rng.integers(count, size=parent_count)
    second_choices = rng.integers(count - 1, size=parent_count)
    children = np.empty((parent_count, joint_count))

    # Tournament selection with 2 candidates: pick two at random and the fitter one becomes a
    # parent. We decided tp keep the tournament small so weaker poses still win sometimes, which keeps
    # more variety in the population instead of everything copying the best pose straight away.
    for child, (first, second) in enumerate(zip(first_choices, second_choices)):
        # second was drawn from count - 1 values, skipping `first` makes sure they are different
        if second >= first:
            second += 1
        winner = first if fitness[first] >= fitness[second] else second
        children[child] = population[winner]

    # Single point crossover. The cut is always between two legs (3, 6, ..., 21) so a child
    # gets all 3 angles of a leg from the same parent. The 3 angles of a leg work together to
    # place its foot, so cutting in the middle of a leg would mostly make bad poses.
    pair_count = parent_count // 2
    cuts = 3 * rng.integers(1, joint_count // 3, size=pair_count)
    crossing = rng.random(pair_count) < settings["crossover_rate"]
    for pair, cut in enumerate(cuts):
        if crossing[pair]:
            first = 2 * pair
            second = first + 1
            # swap the tails of the two children after the cut
            first_tail = children[first, cut:].copy()
            children[first, cut:] = children[second, cut:]
            children[second, cut:] = first_tail

    # Mutation: each gene has a small chance to move up or down by a random amount, up to
    # mutation_size of that joint's range. This brings in angle values that no parent had,
    # which crossover can't do on its own.
    children = children[:count - 1]                    # leave one place for the elite
    mutate = rng.random(children.shape) < settings["mutation_rate"]
    changes = rng.uniform(-1, 1, children.shape) * settings["mutation_size"] * (upper - lower)
    for child, joint in np.argwhere(mutate):
        children[child, joint] += changes[child, joint]
    children = np.clip(children, lower, upper)          # stay inside the joint limits
    # elitism: the best pose is copied over unchanged so the best fitness can never go down
    return np.vstack((population[best], children))


def search_pose(target, previous_pose, foot_positions, limits, floor, settings, seed,
                *, existing_pose=None, continuity_weight=0.003):
    """Run the GA for one frame. Returns the best pose and the fitness history (best and mean)."""
    lower, upper = limits
    rng = np.random.default_rng(seed)
    count = settings["population"]
    population = rng.uniform(lower, upper, size=(count, len(lower)))

    # The feet only move a little between frames, so 80% of the starting population is put
    # close to the last pose (and the last pose itself is included). The other 20% stay random
    # over the whole range so there is still some variety.
    nearby = int(0.8 * count)
    offsets = rng.uniform(-1, 1, size=(nearby, len(lower)))
    population[:nearby] = previous_pose + offsets * settings["start_spread"] * (upper - lower)
    population[0] = previous_pose
    # refine_cycle_join passes the current answer in, so the search can't end up worse than it
    if existing_pose is not None:
        population[1] = existing_pose
    population = np.clip(population, lower, upper)

    # Stopping rule: a fixed number of generations. We save the best and mean fitness of every
    # generation (generation 0 is the starting population) to plot the convergence.
    history = []
    generations = settings["generations"]
    for generation in range(generations + 1):
        fitness = pose_fitness(poses=population, target=target, previous_pose=previous_pose,
                               foot_positions=foot_positions, floor=floor,
                               continuity_weight=continuity_weight)
        best = int(np.argmax(fitness))
        history.append([fitness[best], fitness.mean()])
        if generation == generations:
            return population[best].copy(), np.asarray(history)
        population = next_population(population, fitness, best, limits, settings, rng)


def refine_cycle_join(angles, targets, foot_positions, limits, floor, settings, seed):
    """Smooth the join between the last frame and the first one, because the walk loops."""
    # Frame 299 goes straight back to frame 0 when the gait repeats, but frame 0 was solved
    # before frame 299 existed. So we ran a few small extra searches on these two frames,
    # using the average of their two neighbours and a higher continuity weight. It is done
    # twice because changing one end changes the neighbour of the other end.
    local = dict(settings, generations=110, start_spread=0.005,
                 mutation_size=0.65 * settings["mutation_size"])
    last = len(angles) - 1
    for attempt, frame in enumerate((last, 0, last, 0)):
        before = angles[frame - 1]
        after = angles[0 if frame == last else frame + 1]
        other_end = before if frame == 0 else after
        anchor = (before + after) / 2
        current = angles[frame]
        candidate, _ = search_pose(
            targets[frame], anchor, foot_positions, limits, floor, local,
            seed + 2001 + attempt, existing_pose=current, continuity_weight=0.06,
        )
        old_score, new_score = pose_fitness(
            np.array([current, candidate]), targets[frame], anchor, foot_positions, floor, 0.06
        )
        # biggest joint jumps (radians) to the neighbours, before and after. We only keep the new
        # pose if it is at least as fit, the biggest jump gets smaller and the jump across the
        # loop doesn't get bigger
        old_seam = np.max(np.abs(current - other_end))
        new_seam = np.max(np.abs(candidate - other_end))
        old_jump = max(np.max(np.abs(current - before)), np.max(np.abs(current - after)))
        new_jump = max(np.max(np.abs(candidate - before)), np.max(np.abs(candidate - after)))
        if new_score >= old_score and new_jump < old_jump and new_seam <= old_seam:
            angles[frame] = candidate


def evolve_cycle(targets, neutral, foot_positions, limits, follow, first, seed):
    """Run the GA for all 300 frames.
    Returns the angles (300, 24), the fitness history of the first search and the loop jump before refining."""
    # the floor is the height of the feet in the neutral standing pose
    floor = foot_positions(np.array([neutral]))[0, 0, 2]
    # the first (big) search starts from standing and solves the frame before frame 0
    # (the last frame, because the walk loops), so frame 0 has a good pose to follow on from
    previous_pose, history = search_pose(
        targets[-1], neutral, foot_positions, limits, floor, first, seed
    )
    # every frame starts from the winner of the frame before. Each frame has its own seed so
    # the run can be repeated exactly
    poses = []
    for frame, target in enumerate(targets):
        previous_pose, _ = search_pose(
            target, previous_pose, foot_positions, limits, floor, follow, seed + frame + 1
        )
        poses.append(previous_pose)
    angles = np.asarray(poses)               # the 300 winning chromosomes, one per frame
    seam_before = np.degrees(np.max(np.abs(angles[-1] - angles[0])))
    refine_cycle_join(angles, targets, foot_positions, limits, floor, follow, seed)
    return angles, history, float(seam_before)
