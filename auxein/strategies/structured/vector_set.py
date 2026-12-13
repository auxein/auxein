"""The default operators for `VectorSetSpace`: perturb, insert, delete, split and merge mutations, and uniform set crossover.

Each kind of change is an operator of its own rather than a mode of one, so that the origin of a child says which one made it
(`"tournament+set_uniform+split"`) and so that a user's own operator joins the mix with a probability like any other. They act
on the items in linear space, with steps relative to the width of the box of an item, and every item they make goes through
`VectorSetSpace.items` (clipped, and repaired if the space has a `repair`). Items that are only passed on keep their bytes.

Host-side by design (design doc §7.2): a genome is a small host value. The random draws come from the run's stream, on its
backend, and are read on the host with `to_numpy`.
"""

from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from auxein.random import RandomStream
from auxein.spaces import VectorSet, VectorSetSpace
from auxein.spaces.vector_set import Matrix
from auxein.strategies.ga.mutation import PolynomialMutation
from auxein.strategies.structured.variation import StructuredMutation, VariationContext, check_weights


def _space(ctx: VariationContext[VectorSet]) -> VectorSetSpace:
    space = ctx.space
    if not isinstance(space, VectorSetSpace):
        raise TypeError(f"the vector set operators need a VectorSetSpace, got {type(space).__name__}")
    return space


def _below(rng: RandomStream, high: int) -> int:
    """A uniform integer in [0, high)."""
    return int(rng.backend.to_numpy(rng.integers(0, high, (1,)))[0])


def _uniform(rng: RandomStream, count: int) -> Matrix:
    return rng.backend.to_numpy(rng.uniform((count,)))


def _noise(space: VectorSetSpace, scale: float, dtype: Any, rng: RandomStream) -> Matrix:
    """A Gaussian step for one item, shape `(1, d)`, with a standard deviation of `scale` box widths in every dimension."""
    draw = rng.backend.to_numpy(rng.normal((1, space.item.dim)))
    return (scale * (space.item.upper - space.item.lower) * draw).astype(dtype)


def _joined(*parts: Matrix) -> VectorSet:
    """The set of the items of several matrices."""
    return VectorSet(np.concatenate(parts))  # pyright: ignore[reportUnknownMemberType]


def _without(vectors: Matrix, *rows: int) -> Matrix:
    keep = np.ones(len(vectors), dtype=bool)
    keep[list(rows)] = False
    return vectors[keep]


def _check_scale(scale: float) -> None:
    if not 0.0 < scale < float("inf"):
        raise ValueError(f"scale must be a positive share of the box width, got {scale}")


class VectorSetPerturb:
    """Moves items by the bounded polynomial mutation of NSGA-II (`PolynomialMutation`), and changes nothing else.

    One item, chosen at random, always moves, and each of the others with probability `1/k` for `k` items: the number of items
    that move does not grow with the set. `eta` sets how local the moves are (the larger, the smaller). `probability` is that
    of each coordinate of a moving item, by default 1: an item is moved as a whole, because one coordinate in hundreds would
    hardly move it.

    References:
        Deb, K. and Goyal, M. (1996). A combined genetic adaptive search (GeneAS) for engineering design. Computer
            Science and Informatics, 26(4), 30-45.
    """

    name = "perturb"

    def __init__(self, eta: float = 20.0, probability: float = 1.0) -> None:
        self._operator = PolynomialMutation(eta, probability)  # validates both
        self.eta, self.probability = eta, probability

    def __repr__(self) -> str:
        return f"VectorSetPerturb(eta={self.eta}, probability={self.probability})"

    def applies(self, genome: VectorSet, ctx: VariationContext[VectorSet]) -> bool:
        return len(genome) >= 1

    def mutate(self, genome: VectorSet, rng: RandomStream, ctx: VariationContext[VectorSet]) -> VectorSet:
        space, backend = _space(ctx), rng.backend
        if not self.applies(genome, ctx):
            return genome
        count = len(genome)
        moving = _uniform(rng, count) < 1.0 / count
        moving[_below(rng, count)] = True
        lower, upper = backend.asarray(space.item.lower), backend.asarray(space.item.upper)
        chosen = backend.asarray(np.array(genome.vectors[moving]))
        moved, _ = self._operator.bounded(lower, upper).mutate(chosen, None, upper - lower, rng, backend)
        vectors = np.array(genome.vectors)
        vectors[moving] = space.items(backend.to_numpy(moved).astype(vectors.dtype))
        return VectorSet(vectors)


class VectorSetInsert:
    """Adds an item: a copy of one of the set's items moved by a Gaussian step with probability `near`, else a random one.

    `scale` is the standard deviation of the step, as a share of the box width. In a high-dimensional box a random item is
    almost surely far from anything that matters, so a space where data says where items belong wants an operator of its own,
    for example one that inserts an item at a data point that no item covers:

        class InsertAtUncovered:
            name = "insert_uncovered"

            def __init__(self, points, radius):
                self.points, self.radius = points, radius

            def __repr__(self):  # part of the run's identity: name what changes its behaviour
                return f"InsertAtUncovered({len(self.points)} points, radius={self.radius})"

            def applies(self, genome, ctx):
                return len(genome) < ctx.space.max_length

            def mutate(self, genome, rng, ctx):
                if not self.applies(genome, ctx):
                    return genome
                gaps = np.linalg.norm(self.points[:, None] - genome.vectors[None], axis=2).min(axis=1, initial=np.inf)
                uncovered = self.points[gaps > self.radius]
                if len(uncovered) == 0:
                    return genome
                pick = int(rng.backend.to_numpy(rng.integers(0, len(uncovered), (1,)))[0])
                new = ctx.space.items(uncovered[[pick]].astype(genome.vectors.dtype))
                return VectorSet(np.concatenate([genome.vectors, new]))

        NSGA2(mutation=[*vector_set_mutations(), (InsertAtUncovered(points, 0.5), 2.0)])
    """

    name = "insert"

    def __init__(self, near: float = 0.5, scale: float = 0.1) -> None:
        if not 0.0 <= near <= 1.0:
            raise ValueError(f"near must be a probability, got {near}")
        _check_scale(scale)
        self.near, self.scale = near, scale

    def __repr__(self) -> str:
        return f"VectorSetInsert(near={self.near}, scale={self.scale})"

    def applies(self, genome: VectorSet, ctx: VariationContext[VectorSet]) -> bool:
        return len(genome) < _space(ctx).max_length

    def mutate(self, genome: VectorSet, rng: RandomStream, ctx: VariationContext[VectorSet]) -> VectorSet:
        space = _space(ctx)
        if not self.applies(genome, ctx):
            return genome
        vectors = genome.vectors
        if len(genome) > 0 and float(_uniform(rng, 1)[0]) < self.near:
            source = vectors[[_below(rng, len(genome))]]
            new = space.items(source + _noise(space, self.scale, vectors.dtype, rng))
        else:
            new = space.sample_items(1, rng).astype(vectors.dtype)
        return _joined(vectors, new)


class VectorSetDelete:
    """Removes one item, chosen at random."""

    name = "delete"

    def __repr__(self) -> str:
        return "VectorSetDelete()"

    def applies(self, genome: VectorSet, ctx: VariationContext[VectorSet]) -> bool:
        return len(genome) > _space(ctx).min_length

    def mutate(self, genome: VectorSet, rng: RandomStream, ctx: VariationContext[VectorSet]) -> VectorSet:
        if not self.applies(genome, ctx):
            return genome
        return VectorSet(_without(genome.vectors, _below(rng, len(genome))))


class VectorSetSplit:
    """Replaces one item, chosen at random, by two copies of it moved apart: `x + s` and `x - s` for one Gaussian step `s` whose
    standard deviation is `scale` box widths. The opposite of `VectorSetMerge`: away from the bounds, and without a repair, the
    mean of the two is the item."""

    name = "split"

    def __init__(self, scale: float = 0.1) -> None:
        _check_scale(scale)
        self.scale = scale

    def __repr__(self) -> str:
        return f"VectorSetSplit(scale={self.scale})"

    def applies(self, genome: VectorSet, ctx: VariationContext[VectorSet]) -> bool:
        return 1 <= len(genome) < _space(ctx).max_length

    def mutate(self, genome: VectorSet, rng: RandomStream, ctx: VariationContext[VectorSet]) -> VectorSet:
        space = _space(ctx)
        if not self.applies(genome, ctx):
            return genome
        row = _below(rng, len(genome))
        item, step = genome.vectors[[row]], _noise(space, self.scale, genome.vectors.dtype, rng)
        return _joined(_without(genome.vectors, row), space.items(item + step), space.items(item - step))


class VectorSetMerge:
    """Replaces the two closest items by their mean. Distances are relative to the box width of each dimension, so that a
    dimension with a large range (a radius next to unit coordinates) does not decide alone. It draws nothing."""

    name = "merge"

    def __repr__(self) -> str:
        return "VectorSetMerge()"

    def applies(self, genome: VectorSet, ctx: VariationContext[VectorSet]) -> bool:
        return len(genome) >= 2 and len(genome) > _space(ctx).min_length

    def mutate(self, genome: VectorSet, rng: RandomStream, ctx: VariationContext[VectorSet]) -> VectorSet:
        space = _space(ctx)
        if not self.applies(genome, ctx):
            return genome
        vectors = genome.vectors
        exact, width = vectors.astype(np.float64), space.item.upper - space.item.lower
        best, pair = float("inf"), (0, 1)
        for i in range(len(vectors) - 1):  # row by row: a (k, k, d) difference would be large for long sets of long vectors
            # subtract, then divide: far from the origin, scaled coordinates would round away the differences between items
            gaps = (((exact[i + 1 :] - exact[i]) / width) ** 2).sum(axis=1)
            j = int(gaps.argmin())
            if float(gaps[j]) < best:
                best, pair = float(gaps[j]), (i, i + 1 + j)
        first, second = vectors[pair[0]], vectors[pair[1]]
        merged = space.items((first + (second - first) / 2)[None, :].astype(vectors.dtype))
        return _joined(_without(vectors, *pair), merged)


def vector_set_mutations(
    perturb: float = 4.0, insert: float = 1.0, delete: float = 1.0, split: float = 1.0, merge: float = 1.0
) -> list[tuple[StructuredMutation[VectorSet], float]]:
    """The default mix of mutations for a `VectorSetSpace`, as the `(operator, probability)` pairs that `mutation=` takes.

    The numbers are relative weights, and an operator with weight 0 is left out. For each child one operator is chosen among
    those that apply to it (nothing is deleted at the minimum length). Extend the list to add operators of your own, or write
    the pairs out to change the parameters of these.
    """
    pairs: Sequence[tuple[StructuredMutation[VectorSet], float]] = (
        (VectorSetPerturb(), perturb),
        (VectorSetInsert(), insert),
        (VectorSetDelete(), delete),
        (VectorSetSplit(), split),
        (VectorSetMerge(), merge),
    )
    check_weights((weight for _, weight in pairs), "the weights of perturb, insert, delete, split and merge")
    return [(operator, weight) for operator, weight in pairs if weight > 0]


class VectorSetCrossover:
    """Uniform set crossover: the child has **every item that both parents have**, and each of the other items of either parent
    with probability ½.

    Keeping the common items is what makes it safe on a population that has converged: the child of two equal parents is
    their copy. (Taking each item of the union with probability ½ would halve it.) Items are the same when their values are
    identical, as for items inherited from a common ancestor; an item and its perturbed copy are two items, so a child can
    get both, which is for `VectorSetMerge`, `VectorSetDelete` and selection to undo. With nothing in common the expected
    length is the mean of the parents'.

    The length is then repaired: a child that is too long drops random items of those that only one parent has, and one that
    is too short takes random ones of those it did not get. No item is made or changed.

    References:
        Syswerda, G. (1989). Uniform crossover in genetic algorithms. Proceedings of the Third International Conference on
            Genetic Algorithms, 2-9.
        Radcliffe, N. J. (1993). Genetic set recombination. Foundations of Genetic Algorithms 2, 203-219.
    """

    name = "set_uniform"

    def __repr__(self) -> str:
        return "VectorSetCrossover()"

    def recombine(self, first: VectorSet, second: VectorSet, rng: RandomStream, ctx: VariationContext[VectorSet]) -> VectorSet:
        space = _space(ctx)
        counts: dict[bytes, list[int]] = {}
        for row, vector in enumerate(second.vectors):
            counts.setdefault(vector.tobytes(), []).append(row)
        common: list[Matrix] = []
        others: list[Matrix] = []
        for vector in first.vectors:
            twins = counts.get(vector.tobytes())
            if twins:  # an item that appears twice in both parents is common twice
                twins.pop()
                common.append(vector)
            else:
                others.append(vector)
        others.extend(second.vectors[row] for row in sorted(row for rows in counts.values() for row in rows))
        if others:
            taken = _uniform(rng, len(others)) < 0.5
            order = cast("list[int]", rng.backend.to_numpy(rng.permutation(len(others))).tolist())
            # in a random order, those taken first: cutting or extending this list drops or adds items at random
            ranked = [i for i in order if taken[i]] + [i for i in order if not taken[i]]
            length = min(max(int(taken.sum()), space.min_length - len(common)), space.max_length - len(common))
            common.extend(others[i] for i in ranked[:length])
        if not common:
            return VectorSet(first.vectors[:0])
        return VectorSet(np.stack(common))  # pyright: ignore[reportUnknownMemberType]


__all__ = [
    "VectorSetCrossover",
    "VectorSetDelete",
    "VectorSetInsert",
    "VectorSetMerge",
    "VectorSetPerturb",
    "VectorSetSplit",
    "vector_set_mutations",
]
