"""The operators of `VectorSetSpace`, alone and inside the structured strategies (design doc §3.3, §4.5)."""

from typing import Any

import numpy as np
import pytest

import auxein
from auxein.backend import Backend
from auxein.core import Evaluation, EvaluationBatch, IdIssuer, Objective, ProblemSpec, Status, StrategyContext
from auxein.core.operators import NoOperatorLog
from auxein.random import RunSeed
from auxein.spaces import Box, VectorSet, VectorSetSpace
from auxein.strategies.structured import (
    SequenceMutation,
    StructuredGeneticAlgorithm,
    VariationContext,
    VectorSetCrossover,
    VectorSetDelete,
    VectorSetInsert,
    VectorSetMerge,
    VectorSetPerturb,
    VectorSetSplit,
    vector_set_mutations,
)

ALL = [VectorSetPerturb(), VectorSetInsert(), VectorSetDelete(), VectorSetSplit(), VectorSetMerge()]


def stream(backend: Backend, seed: int = 1):
    return RunSeed(seed).stream("strategy", backend=backend)


def context(space: Any) -> VariationContext[Any]:
    return VariationContext(space, getattr(space, "codec", None), NoOperatorLog(), 0)


def unit(item):
    return item / np.linalg.norm(item)


def rows(genome: VectorSet) -> set[bytes]:
    return {v.tobytes() for v in genome.vectors}


def spaces():
    for low, high in ((0, 1), (0, 5), (1, 1), (1, 4), (3, 3), (2, 6)):
        yield VectorSetSpace(Box([-1.0, 0.1], [1.0, 0.3]), low, high)  # float32 cannot represent 0.1 and 0.3
    yield VectorSetSpace(Box(-1.0, 1.0, dim=3), 1, 4, repair=unit)


# --- every operator keeps genomes in the space ---


@pytest.mark.parametrize("operator", ALL, ids=lambda o: o.name)
def test_every_mutation_keeps_bounds_length_precision_and_repair_and_leaves_its_parent_alone(operator, backend: Backend):
    for space in spaces():
        rng, ctx = stream(backend), context(space)
        for genome in space.sample_genomes(30, rng, backend):
            before = genome.vectors.tobytes()
            child = operator.mutate(genome, rng, ctx)
            assert space.contains(child) and str(child.vectors.dtype) == backend.precision
            assert genome.vectors.tobytes() == before
            if not operator.applies(genome, ctx):
                assert child is genome
            if space.repair is not None:
                np.testing.assert_allclose(np.linalg.norm(child.vectors, axis=1), 1.0, rtol=1e-6)


def test_every_crossover_child_is_in_the_space_and_holds_only_its_parents_items(backend: Backend):
    for space in spaces():
        rng, ctx = stream(backend), context(space)
        genomes = space.sample_genomes(40, rng, backend)
        for first, second in zip(genomes, reversed(genomes), strict=True):
            child = VectorSetCrossover().recombine(first, second, rng, ctx)
            assert space.contains(child) and str(child.vectors.dtype) == backend.precision
            assert rows(child) <= rows(first) | rows(second)


# --- what each one does ---

SPACE = VectorSetSpace(Box([-1.0, 0.0], [1.0, 100.0]), 1, 6)


def test_each_mutation_does_what_its_name_says(backend: Backend):
    rng, ctx = stream(backend), context(SPACE)
    changed = {op.name: 0 for op in ALL}
    expected = {"perturb": 0, "insert": 1, "delete": -1, "split": 1, "merge": -1}
    for genome in SPACE.sample_genomes(60, rng, backend):
        for op in ALL:
            if not op.applies(genome, ctx):
                continue
            child = op.mutate(genome, rng, ctx)
            kept = len(rows(genome) & rows(child))  # the items passed on are passed on byte for byte
            assert len(child) == len(genome) + expected[op.name]
            assert kept == {"insert": len(genome), "delete": len(genome) - 1, "split": len(genome) - 1, "merge": len(genome) - 2}.get(
                op.name, kept
            )
            changed[op.name] += child != genome
    assert all(count > 20 for count in changed.values())


def test_perturb_moves_about_two_items_whatever_the_size_of_the_set():
    space, rng = VectorSetSpace(Box(-1.0, 1.0, dim=2), 40, 40), stream(Backend())
    (genome,) = space.sample_genomes(1, rng, Backend())
    moved = [40 - len(rows(genome) & rows(VectorSetPerturb().mutate(genome, rng, context(space)))) for _ in range(400)]
    assert min(moved) == 1 and 1.8 < np.mean(moved) < 2.2  # one for certain, and each of the others with probability 1/40


def test_perturb_leaves_a_dimension_whose_bounds_coincide_in_the_precision_alone(backend: Backend):
    space = VectorSetSpace(Box([1.0, -1.0], [1.0 + 1e-8, 1.0]), 1, 4)  # the first range holds one float32 number
    rng, ctx = stream(backend), context(space)
    for genome in space.sample_genomes(20, rng, backend):
        child = VectorSetPerturb().mutate(genome, rng, ctx)
        assert space.contains(child) and child != genome


def test_split_is_symmetric_and_merge_takes_the_closest_pair_relative_to_the_box():
    rng, ctx = stream(Backend()), context(SPACE)
    genome = VectorSet(np.array([[0.1, 50.0]]))
    halves = VectorSetSplit(scale=0.01).mutate(genome, rng, ctx)
    np.testing.assert_allclose(halves.vectors.mean(axis=0), [0.1, 50.0])
    np.testing.assert_allclose(VectorSetMerge().mutate(halves, rng, ctx).vectors, genome.vectors)
    # the second dimension is 50 times wider: in raw units the pair in it (2 apart) is the farthest, relative to the box the closest
    three = VectorSet(np.array([[-0.9, 10.0], [-0.9, 12.0], [0.0, 10.0]]))
    merged = VectorSetMerge().mutate(three, rng, ctx)
    assert merged == VectorSet(np.array([[-0.9, 11.0], [0.0, 10.0]]))


def test_merge_takes_the_closest_pair_of_a_narrow_box_far_from_the_origin():
    """At 1e16 the next float64 number is 2 away: coordinates divided by the width before the subtraction lose the difference."""
    space = VectorSetSpace(Box(1e16, 1e16 + 6, dim=1), 1, 4)
    three = VectorSet(1e16 + np.array([[0.0], [4.0], [6.0]]))
    merged = VectorSetMerge().mutate(three, stream(Backend()), context(space))
    assert len(merged) == 2 and merged.vectors[0, 0] == 1e16 and merged.vectors[1, 0] >= 1e16 + 4


def test_insert_copies_an_item_nearby_or_draws_one():
    rng, ctx = stream(Backend()), context(SPACE)
    genome = VectorSet(np.array([[0.5, 50.0]]))

    def gaps(operator):
        out = []
        for _ in range(200):
            child = operator.mutate(genome, rng, ctx)
            (new,) = [v for v in child.vectors if v.tobytes() not in rows(genome)]
            out.append(np.abs((new - genome.vectors[0]) / [2.0, 100.0]).max())
        return np.array(out)

    assert gaps(VectorSetInsert(near=1.0, scale=0.01)).max() < 0.06
    assert gaps(VectorSetInsert(near=0.0)).max() > 0.5


def test_crossover_keeps_what_the_parents_share_so_equal_parents_have_an_equal_child(backend: Backend):
    """Taking each item of the union with probability ½ would halve a converged population in every generation."""
    space = VectorSetSpace(Box(-1.0, 1.0, dim=3), 1, 12)
    rng, ctx, cross = stream(backend), context(space), VectorSetCrossover()
    pool = space.item.sample_genomes(12, rng, backend)
    host = backend.to_numpy(pool)
    same = VectorSet(host[:8])
    assert all(cross.recombine(same, same, rng, ctx) == same for _ in range(20))
    first, second = VectorSet(host[:8]), VectorSet(host[4:12])
    children = [cross.recombine(first, second, rng, ctx) for _ in range(300)]
    assert all(rows(VectorSet(host[4:8])) <= rows(c) for c in children)
    assert 7.7 < np.mean([len(c) for c in children]) < 8.3  # 4 in common, and half of the other 8
    twice = VectorSet(np.concatenate([host[:1], host[:1], host[1:2]]))
    assert cross.recombine(twice, twice, rng, ctx) == twice  # an item that appears twice in both is common twice


def test_crossover_repairs_the_length_at_random():
    rng, cross = stream(Backend()), VectorSetCrossover()
    tight = VectorSetSpace(Box(-1.0, 1.0, dim=2), 4, 4)
    a, b = tight.sample_genomes(2, rng, Backend())
    children = [cross.recombine(a, b, rng, context(tight)) for _ in range(400)]
    assert all(len(c) == 4 for c in children)
    share = np.mean([len(rows(c) & rows(a)) for c in children])
    assert 1.8 < share < 2.2  # neither parent is preferred when items are dropped or added
    empty = VectorSet(np.zeros((0, 2)))
    assert cross.recombine(empty, empty, rng, context(VectorSetSpace(Box(-1.0, 1.0, dim=2), 0, 4))) == empty


def test_the_operators_check_their_arguments_and_their_space():
    with pytest.raises(ValueError, match="eta"):
        VectorSetPerturb(eta=-1.0)
    with pytest.raises(ValueError, match="probability"):
        VectorSetPerturb(probability=0.0)
    with pytest.raises(ValueError, match="near"):
        VectorSetInsert(near=1.5)
    for make in (VectorSetInsert, VectorSetSplit):
        with pytest.raises(ValueError, match="scale"):
            make(scale=0.0)
    box = VariationContext(Box(0.0, 1.0, dim=2), None, NoOperatorLog(), 0)
    for op in ALL:
        with pytest.raises(TypeError, match="need a VectorSetSpace"):
            op.mutate(VectorSet(np.ones((2, 2))), stream(Backend()), box)  # type: ignore[arg-type]


def test_the_default_mix_can_be_reweighted_and_every_parameter_is_in_its_description():
    assert [op.name for op, _ in vector_set_mutations()] == ["perturb", "insert", "delete", "split", "merge"]
    assert [(op.name, w) for op, w in vector_set_mutations(perturb=2.0, insert=0, split=0)] == [
        ("perturb", 2.0),
        ("delete", 1.0),
        ("merge", 1.0),
    ]
    overflow = {"perturb": 1e308, "insert": 1e308}  # each is finite, the sum is not
    for bad in (
        {"perturb": -1.0},
        {"perturb": float("nan")},
        {"perturb": float("inf")},
        overflow,
        dict.fromkeys(("perturb", "insert", "delete", "split", "merge"), 0.0),
    ):
        with pytest.raises(ValueError, match="weights"):
            vector_set_mutations(**bad)
    assert repr(VectorSetPerturb(eta=7.0)) != repr(VectorSetPerturb()) and repr(VectorSetInsert(scale=0.2)) != repr(VectorSetInsert())


# --- inside the strategies ---


def bind(strategy: Any, backend: Backend, space: Any = SPACE, objectives: int = 2):
    issuer = IdIssuer()
    spec = ProblemSpec(space, tuple(Objective(f"f{i}") for i in range(objectives)))
    strategy.bind(spec, StrategyContext(stream(backend), backend, issuer.next))
    return strategy


def tell(strategy: Any, batch: Any, objectives: int = 2) -> None:
    def values(genome):
        return {"f0": float(len(genome)), "f1": -float(genome.vectors.sum())} if objectives == 2 else {"f0": float(len(genome))}

    strategy.tell(EvaluationBatch([Evaluation(c, Status.OK, values(c.genome)) for c in batch.candidates]))


def test_nsga2_and_the_structured_ga_work_on_the_space_without_operators_and_name_them_in_the_origins(backend: Backend):
    for strategy, objectives in ((auxein.NSGA2(20, 20), 2), (StructuredGeneticAlgorithm(20, 20), 1)):
        bind(strategy, backend, objectives=objectives)
        seen = set()
        for _ in range(12):
            batch = strategy.ask(20)
            assert all(SPACE.contains(c.genome) for c in batch.candidates)
            seen |= {c.origin for c in batch.candidates}
            tell(strategy, batch, objectives)
        assert {o.split("+")[-1] for o in seen} == {"init", "perturb", "insert", "delete", "split", "merge"}
        assert "tournament+set_uniform+split" in seen


def test_an_operation_that_cannot_happen_is_never_chosen(backend: Backend):
    """At a fixed length nothing can be inserted, deleted, split or merged: every child is perturbed, and its origin says so."""
    strategy = bind(auxein.NSGA2(20, 20), backend, VectorSetSpace(Box(-1.0, 1.0, dim=2), 3, 3))
    tell(strategy, strategy.ask(20))
    assert {c.origin.split("+")[-1] for c in strategy.ask(20).candidates} == {"perturb"}


def test_a_child_that_no_operator_applies_to_is_a_copy(backend: Backend):
    mutation = [(VectorSetDelete(), 1.0), (VectorSetInsert(), 1.0)]
    strategy = bind(auxein.NSGA2(8, 8, mutation=mutation, crossover_probability=0.0), backend, VectorSetSpace(Box(-1.0, 1.0, dim=2), 2, 2))
    first = strategy.ask(8)
    tell(strategy, first)
    parents = {c.genome for c in first.candidates}
    assert all(c.genome in parents for c in strategy.ask(8).candidates)


def test_operators_without_applies_are_always_candidates(backend: Backend):
    """The hook is optional: an operator that predates it (or a user's own) is chosen by its probability alone."""

    class Nothing:
        name = "nothing"

        def mutate(self, genome, rng, ctx):
            return genome

    assert not hasattr(SequenceMutation(), "applies")
    strategy = bind(auxein.NSGA2(30, 30, mutation=[(Nothing(), 1.0), (VectorSetPerturb(), 1.0)]), backend)
    tell(strategy, strategy.ask(30))
    assert {c.origin.split("+")[-1] for c in strategy.ask(30).candidates} == {"nothing", "perturb"}


def test_a_mix_without_the_hook_makes_one_draw_per_child_even_with_a_zero_probability(backend: Backend):
    """Such a mix must draw what it drew before the hook existed, or the recordings made then would not replay. A mix of the
    same operator twice makes one draw per child and always picks it, so it gives the children to expect."""

    class Plain:
        name = "plain"

        def mutate(self, genome, rng, ctx):
            return VectorSetPerturb().mutate(genome, rng, ctx)

    class Never(Plain):
        name = "never"

    def children(mutation: Any) -> list[tuple[VectorSet, str]]:
        strategy = bind(auxein.NSGA2(10, 10, mutation=mutation), backend)
        tell(strategy, strategy.ask(10))
        return [(c.genome, c.origin) for c in strategy.ask(10).candidates]

    expected = children([(Plain(), 0.5), (Plain(), 0.5)])
    assert children([(Never(), 0.0), (Plain(), 1.0)]) == expected == children([(Plain(), 1.0), (Never(), 0.0)])


def test_the_operator_of_the_documentation_works():
    """The class in the docstring of `VectorSetInsert`, run as it is printed there."""
    import inspect
    import textwrap

    text = inspect.getdoc(VectorSetInsert)
    assert text is not None
    code = textwrap.dedent(text[text.index("    class InsertAtUncovered") :])
    points = np.random.default_rng(0).uniform(-1.0, 1.0, (50, 2))
    namespace: dict[str, Any] = {"np": np, "VectorSet": VectorSet, "NSGA2": auxein.NSGA2, "points": points}
    exec(code, {**namespace, "vector_set_mutations": vector_set_mutations}, namespace)
    space = VectorSetSpace(Box(-1.0, 1.0, dim=2), 0, 6)
    operator = namespace["InsertAtUncovered"](points, 0.5)
    known = {p.tobytes() for p in points}
    grown = operator.mutate(VectorSet(np.zeros((0, 2))), stream(Backend()), context(space))
    assert len(grown) == 1 and rows(grown) <= known
    strategy = bind(auxein.NSGA2(40, 40, mutation=[*vector_set_mutations(), (operator, 2.0)]), Backend(), space)
    tell(strategy, strategy.ask(40))
    assert "insert_uncovered" in {c.origin.split("+")[-1] for c in strategy.ask(40).candidates}
