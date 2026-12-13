"""How user callables are described: everything visible that changes the values, nothing that changes between processes."""

import collections
import dataclasses
import functools
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from auxein.backend import Backend
from auxein.spaces.describe import describe_callable

ROOT = Path(__file__).resolve().parents[2]


def fit(x: Any, **options: Any) -> Any:
    return x


class Model:
    def predict(self, x: Any) -> Any:
        return x


class Holder:
    """Describes itself with the repr of something that has an address in its own."""

    def __init__(self, model: object) -> None:
        self.model = model

    def __repr__(self) -> str:
        return f"Holder({self.model!r})"

    def __call__(self, x: Any) -> Any:
        return x


class Printing(Model):
    def describe(self) -> None:
        """Prints a summary, as some libraries do: not a description."""


class Asking(Model):
    def describe(self, verbose: bool) -> str:
        raise AssertionError("not callable without arguments")


def label(**options: Any) -> str:
    return describe_callable(functools.partial(fit, **options))


def test_the_arguments_of_a_partial_are_shown():
    assert describe_callable(functools.partial(fit, 3, scale=0.5, name="a")) == "fit(3, scale=0.5, name='a')"
    assert label(v=[1, (2,), (3, 4)], d={"k": None}) == "fit(v=[1, (2,), (3, 4)], d={'k': None})"
    assert label(inner=functools.partial(fit, k=1), f=fit, ufunc=len) == "fit(inner=fit(k=1), f=fit, ufunc=len)"


def test_an_array_is_shown_by_a_digest_of_all_its_values(backend: Backend):
    """The repr of a large array leaves out its middle, so data that changed there would look the same."""
    values = np.linspace(0.0, 1.0, 5000)
    changed = values.copy()
    changed[2500] += 0.25
    first, again, other = (label(x=backend.asarray(v)) for v in (values, values.copy(), changed))
    assert first == again != other and "shape=(5000,)" in first and backend.precision in first and len(first) < 120
    assert label(x=[backend.asarray(values)]) != label(x=[backend.asarray(changed)])


N, MIDDLE = 5000, 2500
"""Large enough for numpy and torch to leave the middle out of a repr, which is where the value changes below."""


def objects(value: float) -> Any:
    array = np.empty(N, dtype=object)
    array[:] = [{"v": 0.0}] * N
    array[MIDDLE] = {"v": value}
    return array


def strings(value: float) -> Any:
    if not hasattr(np.dtypes, "StringDType"):
        pytest.skip("variable-width strings came with numpy 2")
    return np.array(["a"] * MIDDLE + [f"a string too long to be stored inline {value}"] + ["a"] * MIDDLE, dtype=np.dtypes.StringDType())


def records(value: float) -> Any:
    array = np.zeros(N, dtype=np.dtype([("flag", "i1"), ("x", "f8")], align=True))
    array["x"][MIDDLE] = value
    return array


def masked(value: float) -> Any:
    return np.ma.array(np.zeros(N), mask=[i == MIDDLE and value > 1.5 for i in range(N)])


@pytest.mark.parametrize("make", [objects, strings, records, masked])
def test_arrays_whose_buffer_is_not_the_values_are_digested_whole(make: Any):
    assert label(x=make(1.0)) == label(x=make(1.0)) != label(x=make(2.0))
    assert "sha256=" in label(x=make(1.0))


@pytest.mark.parametrize("kind", ["bfloat16", "coo", "csr", "csc", "quantized", "conjugate", "gradient", "scalar"])
def test_tensors_in_dtypes_and_layouts_that_numpy_does_not_have_are_digested_whole(kind: str):
    torch = pytest.importorskip("torch")

    def make(value: float) -> Any:
        dense = torch.ones(N)
        dense[MIDDLE] = value
        return {
            "bfloat16": lambda: dense.to(torch.bfloat16),
            "coo": lambda: dense.to_sparse(),
            "csr": lambda: dense.reshape(50, 100).to_sparse_csr(),
            "csc": lambda: dense.reshape(50, 100).to_sparse_csc(),
            "quantized": lambda: torch.quantize_per_tensor(dense, 0.1, 0, torch.qint8),
            "conjugate": lambda: torch.complex(dense, dense).conj(),
            "gradient": lambda: dense.requires_grad_(),
            "scalar": lambda: torch.tensor(value, dtype=torch.bfloat16),
        }[kind]()

    assert label(x=make(1.0)) == label(x=make(1.0)) != label(x=make(2.0))
    assert "sha256=" in label(x=make(1.0))


def test_the_fill_value_of_a_masked_array_is_in_its_digest():
    """It is what a callable gets from `filled()`, so it changes the values although the data and the mask are the same."""

    def make(fill_value: float) -> Any:
        return np.ma.array([1.0, 2.0], mask=[False, True], fill_value=fill_value)

    assert label(x=make(0.0)) == label(x=make(0.0)) != label(x=make(9.0))


def test_the_layout_of_a_sparse_tensor_is_in_its_digest():
    """A matrix by rows and its transpose by columns have the same components, but not the same values."""
    torch = pytest.importorskip("torch")
    matrix = torch.tensor([[0.0, 1.0], [0.0, 2.0]])
    rows, columns = matrix.to_sparse_csr(), matrix.T.to_sparse_csc()
    assert torch.equal(rows.crow_indices(), columns.ccol_indices()) and torch.equal(rows.col_indices(), columns.row_indices())
    assert torch.equal(rows.values(), columns.values())
    assert label(x=rows) == label(x=matrix.to_sparse_csr()) != label(x=columns)


def test_a_container_that_holds_itself_is_described_up_to_there():
    """It is a valid argument, and following it for ever would stop the run from starting."""
    items: list[Any] = []
    items.append(items)
    assert label(x=items) == "fit(x=[<cycle 1 up>])"
    mapping: dict[str, Any] = {"k": 1}
    mapping["me"] = mapping
    assert label(x=mapping) == "fit(x={'k': 1, 'me': <cycle 1 up>})"
    inner: list[Any] = []
    inner.append((inner,))
    assert label(x=(inner,)) == "fit(x=([(<cycle 2 up>,)],))"
    held: list[Any] = []
    bound = functools.partial(fit, held)
    held.append(bound)
    assert describe_callable(bound) == "fit([<cycle 2 up>])"
    array = np.empty(1, dtype=object)
    array[0] = array
    assert "sha256=" in label(x=array)
    shared = [1]
    assert label(x=[shared, shared]) == "fit(x=[[1], [1]])"  # met twice, but not inside itself


def test_no_label_holds_a_memory_address():
    for labelled in (label(m=Model()), label(m=[Model()], f=lambda x: x), describe_callable(Holder(Model())), label(h=Holder(fit))):
        assert "0x" not in labelled and labelled
    assert label(m=Model()) == label(m=Model())
    assert describe_callable(Model().predict) == "Model.predict"


@dataclasses.dataclass
class Source:
    path: str

    def __call__(self, x: Any) -> Any:
        return x


class Unquoted(Source):
    def __repr__(self) -> str:
        return f"Unquoted({self.path})"


class Describing(Source):
    def describe(self) -> str:
        return f"Describing({self.path!r})"


@pytest.mark.parametrize("text", ["data at 0x{}", "<data at 0x{}>", "it's <data at 0x{}>", '"it\'s" <data at 0x{}>', "\\' <\n at 0x{}>"])
@pytest.mark.parametrize("make", [str, Path, Source, Describing, re.compile, lambda t: collections.deque([t]), lambda t: {t: [t]}])
def test_text_that_looks_like_an_address_is_kept_in_quotes(make: Any, text: str):
    """A path or a name is a parameter: without a part of it, a run would resume with other data."""
    first, other = (make(text.format(n)) for n in (10, 20))
    assert label(x=first) == label(x=make(text.format(10))) != label(x=other)
    if callable(first):
        assert describe_callable(first) != describe_callable(other)


def test_text_that_looks_like_an_address_is_kept_outside_angle_brackets():
    assert describe_callable(Unquoted("data at 0x10")) == "Unquoted(data at 0x10)"


def test_an_address_next_to_quoted_text_is_removed():
    nested = label(h=Holder([Model(), "a at 0x10", lambda x: x, "it's", Model()]))
    assert nested.count("0x") == 1 and "'a at 0x10'" in nested
    assert nested == label(h=Holder([Model(), "a at 0x10", lambda x: x, "it's", Model()]))

    class Apostrophe(Model):
        def __repr__(self) -> str:
            return f"a user's {object.__repr__(self)}, isn't it"

    assert "0x" not in label(x=Apostrophe())


def test_a_describe_that_is_something_else_is_ignored():
    assert describe_callable(Printing().predict) == describe_callable(Asking().predict) == "Model.predict"


def test_labels_are_the_same_in_every_process():
    """Addresses and the order of sets of strings change from one process to the next, and a run is resumed in another one."""
    code = (
        "import functools, numpy as np\n"
        "from tests.spaces.describe_test import Holder, Model, fit, label\n"
        "print(label(m=Model(), s={'a', 'b', 'c', 'd'}, z=frozenset('xyz'), h=Holder(Model()), f=fit, x=np.arange(9.0)))"
    )
    seen = [
        subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True
        ).stdout
        for seed in ("1", "2")
    ]
    assert seen[0] == seen[1] and "{'a', 'b', 'c', 'd'}" in seen[0]
