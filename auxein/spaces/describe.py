"""How a callable given by the user is described in run metadata. It lives here, below `auxein.core`, because the spaces, the
evaluators and the aggregators need it."""

import functools
import hashlib
import inspect
import re
from collections.abc import Callable, Iterable
from typing import Any, cast

import numpy as np

from auxein.backend import is_array
from auxein.backend.devices import import_torch

_TOKEN = re.compile(
    r"""(?<!\w)[bBrRuU]?(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")"""  # a quoted string; not the apostrophe of "a user's"
    r"""|(?P<address>\ at\ 0x[0-9a-fA-F]+\b)|->|[<>]""",
    re.DOTALL,
)


def _name_of(function: object) -> str:
    if isinstance(function, np.ufunc):  # before numpy 2 a ufunc has no `__qualname__`
        return function.__name__
    return str(getattr(function, "__qualname__", type(function).__name__))


def _without_addresses(text: str) -> str:
    """The text of a repr without memory addresses, also those inside another repr.

    Only what Python writes as an address is one: ` at 0x...` between angle brackets, `<Model object at 0x7f...>`, and not in
    quotes. Anywhere else it is a parameter (a path, a name), and without it two different objects would look the same."""
    kept: list[str] = []
    depth = end = 0
    for token in _TOKEN.finditer(text):
        if token[0] == "<":
            depth += 1
        elif token[0] == ">":
            depth = max(depth - 1, 0)
        elif token["address"] and depth:
            kept.append(text[end : token.start()])
            end = token.end()
    return "".join(kept) + text[end:]


def _repr(value: object) -> str:
    """The repr without memory addresses, which are in the default repr of objects and functions, also inside another repr."""
    return repr(value) if isinstance(value, (str, bytes, bytearray)) else _without_addresses(repr(value))


def _described(instance: object) -> str | None:
    """What an object says of itself, with its parameters: its `describe()`, or the repr of its own class, or None.

    A `describe` that needs arguments or returns nothing is something else with the same name, and is ignored."""
    describe = getattr(instance, "describe", None)
    if callable(describe):
        try:
            inspect.signature(describe).bind()
        except (TypeError, ValueError):
            said = None
        else:
            said = describe()
        if said is not None:
            return _without_addresses(str(said))
    return _repr(instance) if type(instance).__repr__ is not object.__repr__ else None


_Path = tuple[int, ...]
"""The ids of the containers being described, outermost first: one that is met again inside itself is a cycle."""


def _digest(parts: Iterable[bytes]) -> str:
    """A digest of a sequence of byte strings, each preceded by its length, so that moving a boundary changes it."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "little"))
        digest.update(part)
    return digest.hexdigest()[:16]


def _host_bytes(array: Any, path: _Path) -> list[bytes]:
    """The complete contents of a numpy array. Its buffer is used only where it holds the values and nothing else: that of
    objects and variable-width strings holds pointers, and that of records and long doubles has undefined padding."""
    parts: list[bytes] = []
    masked: Any = array  # kept apart: the check below narrows `array` to a type whose contents are unknown
    if isinstance(array, np.ma.MaskedArray):
        parts = [
            np.asarray(masked.mask).tobytes(),
            _value(masked.fill_value, path).encode("utf-8", "backslashreplace"),
        ]
        array = masked.data
    host: Any = np.asarray(array)
    if host.dtype.kind in "OTV" or host.dtype.char in "gG":
        return parts + [_value(element, path).encode("utf-8", "backslashreplace") for element in host.ravel().tolist()]
    return [*parts, host.tobytes()]


def _tensor_bytes(tensor: Any) -> list[bytes]:
    """The complete contents of a torch tensor, also in the dtypes and layouts that numpy does not have."""
    torch = import_torch()
    tensor = tensor.detach()
    if tensor.layout == torch.sparse_coo:
        tensor = tensor.coalesce()  # the order of the entries, and whether one is given in parts, do not change the values
        parts = (tensor.indices(), tensor.values())
    elif tensor.layout in (torch.sparse_csr, torch.sparse_bsr):
        parts = (tensor.crow_indices(), tensor.col_indices(), tensor.values())
    elif tensor.layout in (torch.sparse_csc, torch.sparse_bsc):
        parts = (tensor.ccol_indices(), tensor.row_indices(), tensor.values())
    elif tensor.is_quantized:
        return [str(tensor.qscheme()).encode(), *_tensor_bytes(tensor.dequantize())]
    else:
        dense = tensor.cpu().resolve_conj().resolve_neg().contiguous().reshape(-1)
        return [dense.view(torch.uint8).numpy().tobytes()]
    return [str(tensor.layout).encode(), *(piece for part in parts for piece in _tensor_bytes(part))]


def _array(array: Any, path: _Path) -> str:
    """An array by its shape, its dtype and a digest of all its values: its repr leaves out the middle of a large one."""
    shape, dtype = tuple(int(size) for size in array.shape), str(array.dtype)
    if isinstance(array, np.ndarray):
        contents = _host_bytes(array, path)
    elif array.is_meta:
        return _repr(array)  # a shape without values
    else:
        contents = _tensor_bytes(array)
    return f"array(shape={shape}, dtype={dtype}, sha256={_digest(contents)})"


def _value(value: object, path: _Path) -> str:
    """`describe_argument` inside the containers of `path`."""
    if id(value) in path:  # how many levels up: the same in every process, unlike the id
        return f"<cycle {len(path) - path.index(id(value))} up>"
    inside = (*path, id(value))
    if is_array(cast("Any", value)):
        return _array(value, inside)
    kind = type(value)
    if kind is list:
        return f"[{', '.join(_value(v, inside) for v in cast('list[object]', value))}]"
    if kind is tuple:
        items = [_value(v, inside) for v in cast("tuple[object, ...]", value)]
        return f"({items[0]},)" if len(items) == 1 else f"({', '.join(items)})"
    if kind is dict:
        pairs = [f"{_value(k, inside)}: {_value(v, inside)}" for k, v in cast("dict[object, object]", value).items()]
        return f"{{{', '.join(pairs)}}}"
    if kind in (set, frozenset) and value:  # the order of a set of strings changes from one process to the next
        items = sorted(_value(v, inside) for v in cast("set[object]", value))
        return f"{{{', '.join(items)}}}" if kind is set else f"frozenset({{{', '.join(items)}}})"
    if isinstance(value, functools.partial) or inspect.isroutine(value):
        return _callable(cast("Callable[..., object]", value), path)
    described = _described(value)
    return _repr(value) if described is None else described


def _callable(source: Callable[..., object], path: _Path) -> str:
    """`describe_callable` inside the containers of `path`."""
    # a partial first: from Python 3.14 it is a method descriptor, which `inspect.isroutine` counts as a routine
    if isinstance(source, functools.partial):
        bound, inside = cast("functools.partial[object]", source), (*path, id(cast("object", source)))
        arguments = [_value(a, inside) for a in bound.args] + [f"{k}={_value(v, inside)}" for k, v in bound.keywords.items()]
        return f"{_callable(bound.func, inside)}({', '.join(arguments)})"
    if inspect.ismethod(source) and not inspect.isclass(source.__self__):  # a classmethod is bound to the class: no state
        owner = _described(source.__self__)
        if owner is not None:
            return f"{owner}.{source.__name__}"
    if inspect.isroutine(source) or isinstance(source, np.ufunc) or hasattr(source, "__qualname__"):
        return _name_of(source)
    return _described(source) or _name_of(source)


def describe_argument(value: object) -> str:
    """How a value given with a callable (a bound argument of a partial, a keyword of `gymnasium.make`) appears in a description,
    by the same rules. Often it is data or a model, not a number."""
    return _value(value, ())


def describe_callable(source: Callable[..., object]) -> str:
    """How a user's callable (a fitness function, a reduction's source, a space's item repair) appears in the description of
    the component that holds it, which is what resume compares (design doc §10.4): it must show everything that changes the
    values, and nothing that changes from one process to the next (a memory address, the order of a set).

    - A method of an object that can describe itself (see below): the object and the method, `Sphere(radius=0.5).project`.
    - A function, any other method, a builtin or anything else with a qualified name of its own (a numpy ufunc): that name, as always.
    - A `functools.partial`: the function's name with the bound arguments, `weighted(0.5, scale=2)`. An array (numpy or torch)
      is shown by its shape, dtype and a digest of all its values, so that changed data is a changed description. A container
      that holds itself is described up to there.
    - A callable object with a `describe()`: what it returns; else with a `__repr__` of its own class: that repr. A
      parameterised callable (fitness weights, a threshold) shows its parameters this way.
    - Any other callable object: its class name.

    What cannot be seen is not shown: the variables of a closure or a lambda, the globals a function reads, and the state of an
    object whose class has neither `describe()` nor a `__repr__`. An array inside an object with one is only as complete as that
    object shows it. Two callables that differ only there have the same description.
    """
    return _callable(source, ())
