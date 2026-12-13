"""How a callable given by the user is described in run metadata. It lives here, below `auxein.core`, because the spaces, the
evaluators and the aggregators need it."""

import functools
import hashlib
import inspect
import re
from collections.abc import Callable
from typing import Any, cast

from auxein.backend import Array, Backend, is_array

_HOST = Backend()
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _name_of(function: object) -> str:
    return str(getattr(function, "__qualname__", type(function).__name__))


def _repr(value: object) -> str:
    """The repr without memory addresses, which are in the default repr of objects and functions, also inside another repr."""
    return repr(value) if isinstance(value, (str, bytes, bytearray)) else _ADDRESS.sub("", repr(value))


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
            return _ADDRESS.sub("", str(said))
    return _repr(instance) if type(instance).__repr__ is not object.__repr__ else None


def _array(array: Array) -> str:
    """An array by its shape, its dtype and a digest of its values: its repr leaves out the middle of a large one."""
    dtype, shape = str(array.dtype), tuple(int(size) for size in array.shape)
    try:
        host = _HOST.to_numpy(array)
    except (TypeError, RuntimeError):  # a torch dtype or layout that numpy does not have
        return _repr(array)
    if host.dtype.hasobject:  # its bytes are pointers
        return _repr(array)
    return f"array(shape={shape}, dtype={dtype}, sha256={hashlib.sha256(host.tobytes()).hexdigest()[:16]})"


def describe_argument(value: object) -> str:
    """How a value given with a callable (a bound argument of a partial, a keyword of `gymnasium.make`) appears in a description,
    by the same rules. Often it is data or a model, not a number."""
    if is_array(cast("Any", value)):
        return _array(cast("Array", value))
    kind = type(value)
    if kind is list:
        return f"[{', '.join(describe_argument(v) for v in cast('list[object]', value))}]"
    if kind is tuple:
        items = [describe_argument(v) for v in cast("tuple[object, ...]", value)]
        return f"({items[0]},)" if len(items) == 1 else f"({', '.join(items)})"
    if kind is dict:
        return (
            "{" + ", ".join(f"{describe_argument(k)}: {describe_argument(v)}" for k, v in cast("dict[object, object]", value).items()) + "}"
        )
    if kind in (set, frozenset) and value:  # the order of a set of strings changes from one process to the next
        items = sorted(describe_argument(v) for v in cast("set[object]", value))
        return f"{{{', '.join(items)}}}" if kind is set else f"frozenset({{{', '.join(items)}}})"
    if isinstance(value, functools.partial) or inspect.isroutine(value):
        return describe_callable(cast("Callable[..., object]", value))
    described = _described(value)
    return _repr(value) if described is None else described


def describe_callable(source: Callable[..., object]) -> str:
    """How a user's callable (a fitness function, a reduction's source, a space's item repair) appears in the description of
    the component that holds it, which is what resume compares (design doc §10.4): it must show everything that changes the
    values, and nothing that changes from one process to the next (a memory address, the order of a set).

    - A method of an object that can describe itself (see below): the object and the method, `Sphere(radius=0.5).project`.
    - A function, any other method, a builtin or anything else with a qualified name of its own (a numpy ufunc): that name, as always.
    - A `functools.partial`: the function's name with the bound arguments, `weighted(0.5, scale=2)`. An array (numpy or torch)
      is shown by its shape, dtype and a digest of its values, so that changed data is a changed description.
    - A callable object with a `describe()`: what it returns; else with a `__repr__` of its own class: that repr. A
      parameterised callable (fitness weights, a threshold) shows its parameters this way.
    - Any other callable object: its class name.

    What cannot be seen is not shown: the variables of a closure or a lambda, the globals a function reads, and the state of an
    object whose class has neither `describe()` nor a `__repr__`. Two that differ only there have the same description.
    """
    # a partial first: from Python 3.14 it is a method descriptor, which `inspect.isroutine` counts as a routine
    if isinstance(source, functools.partial):
        bound = cast("functools.partial[object]", source)
        arguments = [describe_argument(a) for a in bound.args] + [f"{k}={describe_argument(v)}" for k, v in bound.keywords.items()]
        return f"{describe_callable(bound.func)}({', '.join(arguments)})"
    if inspect.ismethod(source) and not inspect.isclass(source.__self__):  # a classmethod is bound to the class: no state
        owner = _described(source.__self__)
        if owner is not None:
            return f"{owner}.{source.__name__}"
    if inspect.isroutine(source) or hasattr(source, "__qualname__"):
        return _name_of(source)
    return _described(source) or _name_of(source)
