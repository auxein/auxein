"""Multi-objective benchmark problems: ZDT1, ZDT2, ZDT3 (two objectives, 30 variables) and DTLZ2 (three, four and five
objectives; 12, 13 and 14 variables).

All variables are in [0, 1] and all objectives are minimised. Unlike the single-objective problems there are no instances
(the problems are fixed, so runs differ by the seed of the algorithm alone) and no shift: what an algorithm is judged on is
how well the set of non-dominated points it has found approximates the **known Pareto front**, which every problem provides as
a dense reference set, together with the reference point at which hypervolume is measured (1.1 times the nadir of the front).
"""

import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import partial

import numpy as np
from pymoo.indicators.hv import HV

REFERENCE_FACTOR = 1.1


class MOProblem(ABC):
    """A multi-objective minimisation problem on [0, 1]^dim."""

    name: str
    dim: int
    n_obj: int
    lower = 0.0
    upper = 1.0

    @abstractmethod
    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """The objective vector of one point, shape `(n_obj,)`."""

    @abstractmethod
    def pareto_front(self) -> np.ndarray:
        """A dense sample of the true Pareto front, shape `(n, n_obj)`: the reference set of IGD+."""

    @property
    def reference_point(self) -> np.ndarray:
        """The point hypervolume is measured against: 1.1 times the nadir of the true front, componentwise."""
        return REFERENCE_FACTOR * self.pareto_front().max(axis=0)

    def front_hypervolume(self) -> float:
        """The hypervolume of the true front, which the results are shown as a share of: that of its dense sample."""
        value = HV(ref_point=self.reference_point)(self.pareto_front())
        assert value is not None
        return float(value)


class _ZDT(MOProblem):
    n_obj = 2

    def __init__(self, dim: int = 30) -> None:
        self.dim = dim

    def _g(self, x: np.ndarray) -> float:
        return float(1.0 + 9.0 * np.mean(x[1:]))


class ZDT1(_ZDT):
    """Convex front `f2 = 1 - sqrt(f1)`."""

    name = "zdt1"

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        f1 = float(x[0])
        g = self._g(x)
        return np.array([f1, g * (1.0 - math.sqrt(f1 / g))])

    def pareto_front(self) -> np.ndarray:
        f1 = np.linspace(0.0, 1.0, 1000)
        return np.stack([f1, 1.0 - np.sqrt(f1)], axis=1)


class ZDT2(_ZDT):
    """Concave front `f2 = 1 - f1^2`."""

    name = "zdt2"

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        f1 = float(x[0])
        g = self._g(x)
        return np.array([f1, g * (1.0 - (f1 / g) ** 2)])

    def pareto_front(self) -> np.ndarray:
        f1 = np.linspace(0.0, 1.0, 1000)
        return np.stack([f1, 1.0 - f1**2], axis=1)


class ZDT3(_ZDT):
    """Disconnected front: five separate pieces of `f2 = 1 - sqrt(f1) - f1 sin(10 pi f1)`."""

    name = "zdt3"
    SEGMENTS = (
        (0.0, 0.0830015349),
        (0.1822287280, 0.2577623634),
        (0.4093136748, 0.4538821041),
        (0.6183967944, 0.6525117038),
        (0.8233317983, 0.8518328654),
    )

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        f1 = float(x[0])
        g = self._g(x)
        return np.array([f1, g * (1.0 - math.sqrt(f1 / g) - (f1 / g) * math.sin(10.0 * math.pi * f1))])

    def pareto_front(self) -> np.ndarray:
        f1 = np.concatenate([np.linspace(low, high, 200) for low, high in self.SEGMENTS])
        return np.stack([f1, 1.0 - np.sqrt(f1) - f1 * np.sin(10.0 * np.pi * f1)], axis=1)


class DTLZ2(MOProblem):
    """The part of the unit sphere with no negative coordinate is the front. `n_obj` objectives; the first `n_obj - 1` variables
    are angles, which move a point along the front, and the other 10 only add distance to it."""

    def __init__(self, n_obj: int = 3) -> None:
        self.name = "dtlz2" if n_obj == 3 else f"dtlz2-{n_obj}"
        self.n_obj = n_obj
        self.dim = n_obj + 9

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        angles = self.n_obj - 1
        radius = 1.0 + float(np.sum((x[angles:] - 0.5) ** 2))
        values = np.empty(self.n_obj)
        for i in range(angles):  # from the last objective to the second
            angle = x[i] * math.pi / 2.0
            values[angles - i] = radius * math.sin(angle)
            radius = radius * math.cos(angle)
        values[0] = radius
        return values

    def pareto_front(self) -> np.ndarray:
        if self.n_obj == 3:
            angles = np.linspace(0.0, math.pi / 2.0, 41)
            a, b = np.meshgrid(angles, angles, indexing="ij")
            return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], axis=-1).reshape(-1, 3)
        # A grid of angles grows too fast with the objectives, so: the points of a regular simplex lattice, projected on the sphere.
        # It has the corners of the front, hence the exact nadir.
        steps = self.LATTICE_STEPS[self.n_obj]
        lattice = np.array([p for p in itertools.product(range(steps + 1), repeat=self.n_obj) if sum(p) == steps], dtype=float)
        return lattice / np.linalg.norm(lattice, axis=1, keepdims=True)

    LATTICE_STEPS = {4: 20, 5: 13}
    """Steps of the lattice by number of objectives: 1,771 and 2,380 points, about as many as the grid has for three (1,681)."""

    def front_hypervolume(self) -> float:
        """Exact above three objectives, where a sample says little: 4,000 points of the front with five objectives have 92% of its
        hypervolume. A point of the reference box is dominated by the front unless it is inside the unit ball."""
        if self.n_obj == 3:
            return super().front_hypervolume()
        ball = math.pi ** (self.n_obj / 2) / math.gamma(self.n_obj / 2 + 1)
        return REFERENCE_FACTOR**self.n_obj - ball / 2**self.n_obj


MO_PROBLEMS: dict[str, Callable[[], MOProblem]] = {
    "zdt1": ZDT1,
    "zdt2": ZDT2,
    "zdt3": ZDT3,
    "dtlz2": DTLZ2,
    "dtlz2-4": partial(DTLZ2, 4),
    "dtlz2-5": partial(DTLZ2, 5),
}


def make_mo_problem(name: str) -> MOProblem:
    try:
        return MO_PROBLEMS[name]()
    except KeyError:
        raise ValueError(f"unknown multi-objective problem {name!r}, available: {sorted(MO_PROBLEMS)}") from None
