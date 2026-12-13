"""How user callables are described: everything visible that changes the values, nothing that changes between processes."""

import functools
import os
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
    assert label(x=np.array([{"a": 1}, None], dtype=object)) == "fit(x=array([{'a': 1}, None], dtype=object))"  # bytes are pointers


def test_a_tensor_that_numpy_cannot_hold_is_shown_by_its_repr():
    torch = pytest.importorskip("torch")
    assert "bfloat16" in label(x=torch.ones(2, dtype=torch.bfloat16))


def test_no_label_holds_a_memory_address():
    for labelled in (label(m=Model()), label(m=[Model()], f=lambda x: x), describe_callable(Holder(Model())), label(h=Holder(fit))):
        assert "0x" not in labelled and labelled
    assert label(m=Model()) == label(m=Model())
    assert describe_callable(Model().predict) == "Model.predict"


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
