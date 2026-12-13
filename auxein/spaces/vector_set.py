"""`VectorSetSpace`: variable-length, unordered sets of real vectors (design doc §4.5).

Host-side by design (design doc §7.2), like every structured genome: a genome is a small immutable value that operators edit
one at a time, so its matrix is a numpy array whatever the run's backend. Sampling draws on the backend and comes to the host.
"""

import base64
import binascii
from collections.abc import Callable
from typing import Any, TypeAlias, cast

import numpy as np
import numpy.typing as npt

from auxein.backend import Array, Backend
from auxein.random import RandomStream
from auxein.spaces.box import Box
from auxein.spaces.codec import CanonicalEncodingError, JsonValue
from auxein.spaces.describe import describe_callable

_HOST = Backend()

Matrix: TypeAlias = npt.NDArray[Any]
"""A `(k, d)` matrix of float32 or float64, one item per row."""

ItemRepair: TypeAlias = Callable[[Matrix], Matrix]
"""A pure function from one item, a vector of shape `(d,)`, to the repaired item."""


def _canonical_order(vectors: Matrix) -> npt.NDArray[np.intp]:
    """The lexicographic order of the rows. The first coordinate almost always decides it, so the other ones (there can be a
    thousand) are only sorted by when it ties."""
    order = vectors[:, 0].argsort(kind="stable")
    first = vectors[order, 0]
    if bool((first[1:] == first[:-1]).any()):
        return np.lexsort(vectors.T[::-1])  # pyright: ignore[reportUnknownMemberType]  # the last key, column 0, is the primary
    return order


class VectorSet:
    """An unordered set of `k` real vectors of dimension `d`: an immutable value around a read-only `(k, d)` matrix.

    `vectors` is the matrix, one item per row, in float32 or float64, ready for a vectorised computation over the items. The
    set has **no order of its own**, but recording, replay and the genome store compare bytes, so the rows are kept in one
    canonical order (lexicographic, by the first coordinate, then the second...) and `-0.0` is stored as `0.0`: two sets with
    the same items are equal, hash alike and encode to the same bytes, however they were built. An item can appear twice.

    What the set holds is its bytes, its shape and its dtype. `vectors` is a new view of those bytes at each access: the values
    are in an immutable buffer, which cannot be made writable, and numpy lets a caller assign the `shape`, `dtype` or `strides`
    of an array even then, which changes the caller's view and not the set (nor the hash, made once). Keep the view in a
    variable in a tight loop.
    """

    __slots__ = ("_data", "_dtype", "_hash", "_shape")

    _data: bytes
    _dtype: np.dtype[Any]
    _hash: int
    _shape: tuple[int, int]

    def __init__(self, vectors: Array) -> None:
        host = _HOST.to_numpy(vectors)
        if host.ndim != 2 or host.shape[1] < 1:
            raise ValueError(f"a VectorSet needs a (k, d) matrix with one item per row, got shape {host.shape}")
        if str(host.dtype) not in ("float32", "float64"):
            raise TypeError(f"a VectorSet holds float32 or float64 values, got {host.dtype}")
        if not bool(np.isfinite(host).all()):
            raise ValueError("the vectors of a VectorSet must be finite")
        host = host + host.dtype.type(0)  # -0.0 becomes 0.0: equal numbers, equal bytes
        host = host[_canonical_order(host)]
        data, shape = host.tobytes(), (int(host.shape[0]), int(host.shape[1]))
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_dtype", host.dtype)
        object.__setattr__(self, "_shape", shape)
        object.__setattr__(self, "_hash", hash((host.dtype.str, shape, data)))

    @property
    def vectors(self) -> Matrix:
        """The items, one per row: a read-only `(k, d)` matrix, a new view of the same memory at each access."""
        return np.ndarray(self._shape, self._dtype, buffer=self._data)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("a VectorSet is immutable: build a new one")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("a VectorSet is immutable: build a new one")

    def __reduce__(self) -> tuple[type["VectorSet"], tuple[Matrix]]:
        return (VectorSet, (np.array(self.vectors),))

    @property
    def dim(self) -> int:
        """The dimension of the items."""
        return self._shape[1]

    def __len__(self) -> int:
        """How many items the set has."""
        return self._shape[0]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VectorSet):
            return NotImplemented
        # finite values without -0.0 in one order: the sets are equal exactly when their bytes are
        return self._dtype == other._dtype and self._shape == other._shape and self._data == other._data

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return f"VectorSet({len(self)} items of dimension {self.dim}, {self._dtype})"


class VectorSetCodec:
    """A vector set as its dtype, its shape and the base64 of its little-endian bytes: an exact round trip in both precisions.

    JSON numbers would be exact too, but larger: 20 float64 items of dimension 1,024 are 405 KB as JSON numbers and 218 KB in
    base64, and in float32 the numbers do not get shorter (their float64 value is written) while the base64 halves.
    """

    def encode(self, genome: VectorSet) -> JsonValue:
        vectors = genome.vectors
        raw = vectors.astype(vectors.dtype.newbyteorder("<"), copy=False).tobytes()
        return {"dtype": str(vectors.dtype), "shape": list(vectors.shape), "data": base64.b64encode(raw).decode("ascii")}

    def decode(self, value: JsonValue) -> VectorSet:
        if not isinstance(value, dict) or set(cast("dict[str, object]", value)) != {"dtype", "shape", "data"}:
            raise CanonicalEncodingError("a vector set is encoded as an object with the keys 'dtype', 'shape' and 'data'")
        fields = cast("dict[str, Any]", value)
        if fields["dtype"] not in ("float32", "float64"):
            raise CanonicalEncodingError(f"a vector set is float32 or float64, not {fields['dtype']!r}")
        dtype = np.dtype(fields["dtype"])
        try:
            raw = base64.b64decode(fields["data"], validate=True)
            shape = tuple(int(size) for size in fields["shape"])
            if len(shape) != 2 or len(raw) != shape[0] * shape[1] * dtype.itemsize:
                raise ValueError(f"{len(raw)} bytes are not a matrix of shape {shape} in {dtype}")
            stored: Matrix = np.ndarray(shape, dtype.newbyteorder("<"), buffer=raw)
            return VectorSet(stored.astype(dtype))
        except (binascii.Error, TypeError, ValueError) as error:
            raise CanonicalEncodingError(f"not an encoded vector set: {error}") from error


class VectorSetSpace:
    """Genomes are `VectorSet`s: between `min_length` and `max_length` real vectors, each inside the box `item`, in no order.

    Think of cluster or topic prototypes (a centroid, or a centroid and a radius in one vector), sensor positions or mixture
    components, when how many there should be is part of the question. An evaluator reads `genome.vectors`, a `(k, d)` matrix;
    sets differ in length, so they go through a `FunctionEvaluator` or an `EpisodeEvaluator`, one candidate at a time.

        space = VectorSetSpace(Box(-1.0, 1.0, dim=384), min_length=2, max_length=40)

    **Sampling** draws a length uniformly, then that many items from `item` (which may have log-scale dimensions). Genomes are
    drawn one after the other, so the first `n` are the same however many are asked for.

    **`repair`** is an optional pure function of one item (a vector of shape `(d,)`, yours to modify, returning the repaired
    one), for items that live on something thinner than a box: projecting centroids back to the unit sphere, for example. It
    is applied to every item that sampling or an operator makes, and the result is clipped to `item`. It is *not* applied
    again to items that are inherited unchanged, so that they keep their exact values from parent to child. It is part of the
    run's identity: its description goes into the metadata, and resuming with another one is refused. The description is the
    function's name, with the parameters of a `functools.partial`, and for an object, or a method of one, what its `describe()`
    or `__repr__` says. The variables of a lambda or a closure, and an object with neither, do not show: a change there is
    **not** noticed, so pass parameters in one of the other ways.

    `NSGA2` and `StructuredGeneticAlgorithm` have default operators for this space (see
    `auxein.strategies.structured.vector_set_mutations` and `VectorSetCrossover`). An operator of your own should build its new
    items with `items(...)`, which clips and repairs them.
    """

    def __init__(self, item: Box, min_length: int, max_length: int, *, repair: ItemRepair | None = None) -> None:
        if not isinstance(item, Box):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"item must be a Box, the space of one vector, got {type(item).__name__}")
        if min_length < 0 or max_length < max(min_length, 1):
            raise ValueError(f"need 0 <= min_length <= max_length and max_length >= 1, got {min_length} and {max_length}")
        if repair is not None and not callable(repair):  # pyright: ignore[reportUnnecessaryCallable]
            raise TypeError(f"repair must be a function of one item, got {repair!r}")
        self.item, self.min_length, self.max_length, self.repair = item, min_length, max_length, repair
        self.codec = VectorSetCodec()

    def __repr__(self) -> str:
        repair = "" if self.repair is None else f", repair={describe_callable(self.repair)}"
        return f"VectorSetSpace({self.item!r}, length {self.min_length}..{self.max_length}{repair})"

    def describe(self) -> dict[str, object]:
        """A description for metadata and resume validation: the box of an item, the bounds and the repair."""
        return {
            "type": "VectorSetSpace",
            "item": self.item.describe(),
            "min_length": self.min_length,
            "max_length": self.max_length,
            "repair": None if self.repair is None else describe_callable(self.repair),
        }

    def items(self, vectors: Matrix) -> Matrix:
        """New items, one per row, brought into the space: clipped to `item`, repaired if the space has a `repair`, and clipped
        again (a projection can round out of the box). The dtype is kept. Call it on what an operator *makes*, not on items it
        passes on unchanged."""
        clipped = cast("Matrix", self.item.clip(vectors))
        if self.repair is None or len(clipped) == 0:
            return clipped
        rows: list[Matrix] = []
        for row in clipped:
            repaired: Matrix = np.asarray(self.repair(np.array(row)), dtype=row.dtype)
            if repaired.shape != row.shape or not bool(np.isfinite(repaired).all()):
                raise ValueError(
                    f"the repair {describe_callable(self.repair)} must return a finite vector of shape {row.shape}, got shape "
                    f"{repaired.shape}{'' if repaired.shape != row.shape else ' with values that are not finite'}"
                )
            rows.append(repaired)
        return cast("Matrix", self.item.clip(np.stack(rows)))  # pyright: ignore[reportUnknownMemberType]

    def sample_items(self, count: int, rng: RandomStream) -> Matrix:
        """`count` random items, on the host in the precision of the stream, repaired."""
        return self.items(rng.backend.to_numpy(self.item.sample_genomes(count, rng, rng.backend)))

    def sample_genomes(self, n: int, rng: RandomStream, backend: Backend) -> list[VectorSet]:
        """`n` sets: for each, a length uniform in [min_length, max_length], then that many items."""
        if n < 0:
            raise ValueError(f"n must not be negative, got {n}")
        if rng.backend != backend:
            raise ValueError(f"the random stream is on {rng.backend} but samples were requested on {backend}")
        genomes: list[VectorSet] = []
        for _ in range(n):
            length = int(backend.to_numpy(rng.integers(self.min_length, self.max_length + 1, (1,)))[0])
            genomes.append(VectorSet(self.sample_items(length, rng)))
        return genomes

    def contains(self, genome: VectorSet) -> bool:
        """Whether a genome is a `VectorSet` of an allowed length whose items are all inside `item`. The repair is not checked."""
        if not isinstance(genome, VectorSet) or genome.dim != self.item.dim:  # pyright: ignore[reportUnnecessaryIsInstance]
            return False
        if not self.min_length <= len(genome) <= self.max_length:
            return False
        values = genome.vectors.astype(np.float64)
        return bool(((values >= self.item.lower) & (values <= self.item.upper)).all())
