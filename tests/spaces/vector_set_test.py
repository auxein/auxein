import functools
import json
import pickle

import numpy as np
import pytest

from auxein.backend import Backend
from auxein.core import Candidate, CandidateId, ListBatch, validate_state_dict
from auxein.random import RunSeed
from auxein.recording.genomes import decode_genome, encode_batch, encode_genome
from auxein.spaces import Box, CanonicalEncodingError, VectorSet, VectorSetSpace, canonical_json, codec_of

HOST = Backend()


def rng(backend: Backend = HOST, seed: int = 1):
    return RunSeed(seed).stream("strategy", backend=backend)


def unit(item):
    return item / np.linalg.norm(item)


def shifted(item, by):
    return item + by


# --- the genome ---


def test_a_set_has_no_order_and_equal_sets_have_equal_bytes_and_hashes():
    rows = np.random.default_rng(0).normal(size=(6, 3))
    a, b = VectorSet(rows), VectorSet(rows[[4, 0, 5, 2, 1, 3]])
    assert a == b and hash(a) == hash(b) and a.vectors.tobytes() == b.vectors.tobytes()
    assert len({a, b}) == 1 and a != VectorSet(rows[:5]) and a != rows.tolist()
    assert a != VectorSet(rows.astype(np.float32))  # another precision is another genome: other bytes
    assert len(a) == 6 and a.dim == 3 and "6 items of dimension 3, float64" in repr(a)


def test_ties_in_the_first_coordinates_are_ordered_by_the_next_and_negative_zero_is_zero():
    rows = np.array([[1.0, 2.0], [1.0, -2.0], [0.0, 5.0], [-0.0, 4.0]])
    ordered = VectorSet(rows)
    assert ordered.vectors.tolist() == [[0.0, 4.0], [0.0, 5.0], [1.0, -2.0], [1.0, 2.0]]
    assert not np.signbit(ordered.vectors[:2, 0]).any()
    assert hash(VectorSet(np.array([[0.0]]))) == hash(VectorSet(np.array([[-0.0]])))
    assert len(VectorSet(np.array([[1.0], [1.0]]))) == 2  # an item can appear twice


def test_a_set_is_immutable_and_does_not_share_memory_with_what_it_was_made_of():
    rows = np.ones((2, 2))
    genome = VectorSet(rows)
    rows[0, 0] = 7.0
    assert genome.vectors.tolist() == [[1.0, 1.0], [1.0, 1.0]]
    with pytest.raises(ValueError, match="read-only"):
        genome.vectors[0, 0] = 2.0
    with pytest.raises(ValueError, match="WRITEABLE"):
        genome.vectors.setflags(write=True)
    with pytest.raises(AttributeError, match="immutable"):
        genome.vectors = rows
    with pytest.raises(AttributeError, match="immutable"):
        del genome.vectors


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # numpy deprecates these assignments, and still allows them
@pytest.mark.parametrize(("attribute", "value"), [("shape", (2, 2)), ("dtype", np.int64), ("strides", (0, 0))])
def test_changing_the_metadata_of_the_matrix_does_not_change_the_set(attribute, value):
    """A read-only array still lets its shape, dtype and strides be assigned: that must only reach the caller's own view."""
    codec = VectorSetSpace(Box(-9.0, 9.0, dim=4), 1, 4).codec
    rows = np.arange(4.0).reshape(1, 4)
    genome, same = VectorSet(rows), VectorSet(rows)
    before, encoded = hash(genome), canonical_json(codec.encode(genome))
    setattr(genome.vectors, attribute, value)
    assert genome == same and hash(genome) == before == hash(same) and len({genome, same}) == 1
    assert len(genome) == 1 and genome.dim == 4 and genome.vectors.dtype == np.float64 and genome.vectors.tolist() == rows.tolist()
    assert canonical_json(codec.encode(genome)) == encoded and pickle.loads(pickle.dumps(genome)) == same


def test_a_set_pickles_to_an_equal_immutable_set():
    genome = VectorSet(np.random.default_rng(1).normal(size=(3, 2)).astype(np.float32))
    copy = pickle.loads(pickle.dumps(genome))
    assert copy == genome and hash(copy) == hash(genome) and copy.vectors.dtype == np.float32 and not copy.vectors.flags.writeable


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (np.ones(3), ValueError, "one item per row"),
        (np.ones((2, 0)), ValueError, "one item per row"),
        (np.ones((2, 2), dtype=np.int64), TypeError, "float32 or float64"),
        (np.array([[1.0, np.nan]]), ValueError, "finite"),
        (np.array([[np.inf]]), ValueError, "finite"),
    ],
)
def test_what_is_not_a_set_of_vectors_is_an_error(value, error, message):
    with pytest.raises(error, match=message):
        VectorSet(value)


# --- the codec ---


@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_the_codec_round_trip_is_exact(precision):
    """Random bit patterns over the whole range of the precision, subnormal numbers included, and every length from 0."""
    generator = np.random.default_rng(2)
    codec = VectorSetSpace(Box(-1.0, 1.0, dim=4), 0, 9).codec
    for count in range(10):
        for _ in range(20):
            rows = np.frombuffer(generator.bytes(count * 4 * precision().itemsize), dtype=precision).reshape(count, 4)
            genome = VectorSet(np.where(np.isfinite(rows), rows, precision(0.5)))
            encoded = canonical_json(codec.encode(genome))
            decoded = codec.decode(json.loads(encoded))
            assert decoded == genome and decoded.vectors.tobytes() == genome.vectors.tobytes() and decoded.vectors.dtype == precision
            assert canonical_json(codec.encode(decoded)) == encoded
    validate_state_dict({"genomes": [codec.encode(genome)]})  # it can go into a checkpoint: JSON, no pickle


def test_the_encoding_is_smaller_than_json_numbers():
    rows = np.random.default_rng(3).uniform(-1.0, 1.0, (20, 1024))
    genome = VectorSet(rows)
    size = len(canonical_json(VectorSetSpace(Box(-1.0, 1.0, dim=1024), 1, 20).codec.encode(genome)))
    assert size < 0.6 * len(canonical_json(rows.tolist()))


@pytest.mark.parametrize(
    "value",
    [
        [[1.0]],
        {"dtype": "float64", "shape": [1, 1]},
        {"dtype": "int64", "shape": [1, 1], "data": "AAAAAAAAAAA="},
        {"dtype": "float64", "shape": [2, 1], "data": "AAAAAAAAAAA="},  # eight bytes are one number, not two
        {"dtype": "float64", "shape": [1], "data": "AAAAAAAAAAA="},
        {"dtype": "float64", "shape": [1, 1], "data": "not base64!"},
        {"dtype": "float64", "shape": [1, 1], "data": "AAAAAAAA+H8="},  # NaN
    ],
)
def test_a_damaged_encoding_is_a_clear_error(value):
    with pytest.raises(CanonicalEncodingError):
        VectorSetSpace(Box(-1.0, 1.0, dim=1), 1, 2).codec.decode(value)


def test_sets_are_recorded_as_canonical_json_through_the_codec():
    space = VectorSetSpace(Box(-1.0, 1.0, dim=2), 1, 4)
    genomes = space.sample_genomes(5, rng(), HOST)
    batch = ListBatch([Candidate(CandidateId(i), g, (), "init", 0) for i, g in enumerate(genomes)])
    for genome, encoded in zip(genomes, encode_batch(batch, space.codec), strict=True):
        assert encoded.kind == "json" and encoded == encode_genome(genome, space.codec)
        assert decode_genome(encoded.kind, encoded.data, None, None, space.codec) == genome
    assert codec_of(space) is space.codec


# --- the space ---


def test_the_space_validates_its_arguments():
    box = Box(-1.0, 1.0, dim=2)
    for low, high in ((3, 2), (-1, 2), (0, 0)):
        with pytest.raises(ValueError, match="min_length"):
            VectorSetSpace(box, low, high)
    with pytest.raises(TypeError, match="must be a Box"):
        VectorSetSpace((-1.0, 1.0), 1, 2)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="repair"):
        VectorSetSpace(box, 1, 2, repair="unit")  # type: ignore[arg-type]


def test_the_space_describes_everything_that_changes_a_run():
    box = Box([-1.0, 0.0], [1.0, 2.0])
    described = VectorSetSpace(box, 1, 4).describe()
    assert described == {"type": "VectorSetSpace", "item": box.describe(), "min_length": 1, "max_length": 4, "repair": None}
    assert json.loads(json.dumps(described)) == described
    assert VectorSetSpace(box, 1, 4, repair=unit).describe()["repair"] == "unit"
    halves = [VectorSetSpace(box, 1, 4, repair=functools.partial(shifted, by=by)) for by in (0.5, 0.25)]
    assert [s.describe()["repair"] for s in halves] == ["shifted(by=0.5)", "shifted(by=0.25)"]  # a changed parameter shows
    assert "length 1..4" in repr(halves[0]) and "shifted(by=0.5)" in repr(halves[0])


def test_samples_are_in_the_space_with_every_length_and_the_precision_of_the_run(backend: Backend):
    # bounds that float32 cannot represent: samples must still lie inside the float64 box
    space = VectorSetSpace(Box([0.1, 1e-4], [0.3, 10.0], log_scale=[False, True]), 0, 4)
    genomes = space.sample_genomes(300, rng(backend), backend)
    assert all(space.contains(g) for g in genomes) and {len(g) for g in genomes} == {0, 1, 2, 3, 4}
    assert all(isinstance(g.vectors, np.ndarray) and str(g.vectors.dtype) == backend.precision for g in genomes)
    assert genomes == space.sample_genomes(300, rng(backend), backend)
    assert genomes != space.sample_genomes(300, rng(backend, 2), backend)
    assert genomes[:20] == space.sample_genomes(20, rng(backend), backend)  # the first ones do not depend on how many are asked


def test_sampling_checks_its_arguments():
    space = VectorSetSpace(Box(-1.0, 1.0, dim=2), 1, 2)
    assert space.sample_genomes(0, rng(), HOST) == []
    with pytest.raises(ValueError, match="negative"):
        space.sample_genomes(-1, rng(), HOST)
    with pytest.raises(ValueError, match="random stream"):
        space.sample_genomes(1, rng(), Backend("numpy", "cpu", "float32"))


def test_contains_checks_type_dimension_length_and_bounds():
    space = VectorSetSpace(Box(-1.0, 1.0, dim=2), 1, 2)
    assert space.contains(VectorSet(np.array([[1.0, -1.0]])))
    assert not space.contains(VectorSet(np.array([[1.0, -1.1]])))
    assert not space.contains(VectorSet(np.zeros((0, 2)))) and not space.contains(VectorSet(np.zeros((3, 2))))
    assert not space.contains(VectorSet(np.zeros((1, 3)))) and not space.contains(np.zeros((1, 2)))  # type: ignore[arg-type]


def test_the_repair_is_applied_to_each_item_and_its_result_stays_in_the_box(backend: Backend):
    space = VectorSetSpace(Box(-1.0, 1.0, dim=5), 1, 6, repair=unit)
    for genome in space.sample_genomes(50, rng(backend), backend):
        np.testing.assert_allclose(np.linalg.norm(genome.vectors, axis=1), 1.0, rtol=1e-6)
        assert space.contains(genome)
    beyond = VectorSetSpace(Box(-1.0, 1.0, dim=2), 1, 2, repair=functools.partial(shifted, by=5.0))
    assert beyond.items(np.zeros((1, 2))).tolist() == [[1.0, 1.0]]  # clipped after the repair
    assert space.items(np.zeros((0, 5))).shape == (0, 5)


def test_a_repair_that_returns_nonsense_is_a_clear_error():
    box = Box(-1.0, 1.0, dim=2)
    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="unit must return a finite vector"):
        VectorSetSpace(box, 1, 2, repair=unit).items(np.zeros((1, 2)))  # 0 / 0
    with pytest.raises(ValueError, match=r"shape \(2,\), got shape \(1,\)"):
        VectorSetSpace(box, 1, 2, repair=lambda item: item[:1]).items(np.zeros((1, 2)))


def test_a_repair_may_change_its_argument_in_place_without_touching_anything_else():
    def zero_first(item):
        item[0] = 0.0
        return item

    vectors = np.full((2, 2), 0.5)
    assert VectorSetSpace(Box(-1.0, 1.0, dim=2), 1, 2, repair=zero_first).items(vectors).tolist() == [[0.0, 0.5]] * 2
    assert vectors.tolist() == [[0.5, 0.5]] * 2
