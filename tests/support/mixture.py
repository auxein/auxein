"""A vector-set fixture, not an example: how many Gaussian components does a sample have, and where are they?

The data are points in R⁸ drawn from 3 to 7 well-separated components. A genome is a set of centres, and the four objectives
pull against each other: the spread of the points around their nearest centre, the separation of the clusters (a simplified
silhouette), the share of the points that a centre covers, and the number of centres. That number is an objective, so a
front holds sets of nearly every size whatever the strategy: what has to be found is the set of the **true size with a
centre at every true one** (`worst_miss`).
"""

import os
import time
from collections.abc import Iterable
from typing import Any

import numpy as np

import auxein
from auxein.spaces import VectorSet, VectorSetSpace

DIM = 8
NOISE = 0.06
"""The standard deviation of a component in each dimension; the centres are at least `MIN_GAP` apart."""
MIN_GAP = 0.9
COVERED = 0.4
"""The radius within which a centre covers a point: the points of a component are about `NOISE * sqrt(DIM)` = 0.17 from its
centre, so a centre that is a little off still covers them, and none covers two components."""
SPACE = VectorSetSpace(auxein.Box(-1.0, 1.0, dim=DIM), 1, 12)
OBJECTIVES = (
    auxein.Objective("spread"),
    auxein.Objective("separation", "maximise"),
    auxein.Objective("coverage", "maximise"),
    auxein.Objective("items"),
)


def true_centres(seed: int) -> np.ndarray:
    """3 to 7 centres in [-0.8, 0.8]⁸, every two of them at least `MIN_GAP` apart."""
    rng = np.random.default_rng([seed, 1])
    count = 3 + seed % 5
    centres: list[np.ndarray] = []
    while len(centres) < count:
        new = rng.uniform(-0.8, 0.8, DIM)
        if all(np.linalg.norm(new - c) >= MIN_GAP for c in centres):
            centres.append(new)
    return np.stack(centres)


class MixtureFitness:
    """The four objectives of a set of centres, on a fixed sample of 40 points per component."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        centres = true_centres(seed)
        noise = np.random.default_rng([seed, 2]).normal(0.0, NOISE, (40 * len(centres), DIM))
        self.points = np.repeat(centres, 40, axis=0) + noise

    def __repr__(self) -> str:
        return f"{type(self).__name__}(seed={self.seed})"

    def __call__(self, genome: VectorSet) -> auxein.Result:
        centres = genome.vectors.astype(np.float64)
        distances = np.sqrt(((self.points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2))
        distances.sort(axis=1)
        nearest = distances[:, 0]
        # the simplified silhouette: how much nearer a point is to its own centre than to the next one, 0 to 1. The distance
        # between the centres themselves would reward sets that sit in opposite corners of the box, away from the data
        separation = float((1.0 - nearest / distances[:, 1]).mean()) if len(centres) > 1 else 0.0
        return auxein.Result(
            {
                "spread": float(nearest.mean()),
                "separation": separation,
                "coverage": float((nearest <= COVERED).mean()),
                "items": float(len(centres)),
            }
        )


class LoggedMixture(MixtureFitness):
    """The same, taking about 3 ms and logging each call, for the runs that are killed (see `tests.support.resumable`)."""

    def __call__(self, genome: VectorSet) -> auxein.Result:
        path = os.environ.get("AUXEIN_CALL_LOG")
        if path:
            with open(path, "a") as handle:
                handle.write("x\n")
        time.sleep(0.003)
        return super().__call__(genome)


def worst_miss(genomes: Iterable[VectorSet], seed: int) -> float:
    """Over the sets of exactly the true size, the smallest worst distance from a true centre to the nearest item, where every
    item is the nearest of exactly one centre (infinite when no set does that)."""
    centres = true_centres(seed)
    best = float("inf")
    for genome in genomes:
        if len(genome) != len(centres):
            continue
        gaps = np.linalg.norm(centres[:, None, :] - genome.vectors[None, :, :], axis=2)
        if len(set(gaps.argmin(axis=1).tolist())) == len(centres):
            best = min(best, float(gaps.min(axis=1).max()))
    return best


def solve(strategy: Any, seed: int, evaluations: int, backend: auxein.Backend | None = None, **over: Any) -> auxein.RunResult[VectorSet]:
    return auxein.run(
        strategy=strategy,
        evaluator=auxein.FunctionEvaluator(MixtureFitness(seed)),
        space=SPACE,
        objectives=OBJECTIVES,
        budget=auxein.Budget(evaluations=evaluations),
        seed=seed,
        backend=backend,
        batch_size=100,
        **over,
    )
