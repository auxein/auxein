"""How a callable given by the user is described in run metadata. It lives here, below `auxein.core`, because both the spaces
and the aggregators need it."""

import functools
import inspect
from collections.abc import Callable
from typing import cast


def _name_of(function: object) -> str:
    return str(getattr(function, "__qualname__", type(function).__name__))


def _described(instance: object) -> str | None:
    """What an object says of itself, with its parameters: its `describe()`, or the repr of its own class, or None."""
    describe = getattr(instance, "describe", None)
    if callable(describe):
        return str(describe())
    return repr(instance) if type(instance).__repr__ is not object.__repr__ else None


def describe_callable(source: Callable[..., object]) -> str:
    """How a user's callable (a reduction's source, a space's item repair) appears in the description of the component that
    holds it, which is what resume compares (design doc §10.4): it must show everything that changes the values, and nothing
    that changes from one process to the next (a memory address).

    - A method of an object that can describe itself (see below): the object and the method, `Sphere(radius=0.5).project`.
    - A function, any other method, a builtin or anything else with a qualified name of its own (a numpy ufunc): that name, as always.
    - A `functools.partial`: the function's name with the bound arguments, `weighted(0.5, scale=2)`.
    - A callable object with a `describe()`: what it returns; else with a `__repr__` of its own class: that repr. A
      parameterised callable (fitness weights, a threshold) shows its parameters this way.
    - Any other callable object: its class name.

    What cannot be seen is not shown: the variables of a closure or a lambda, and the state of an object whose class has
    neither `describe()` nor a `__repr__`. Two that differ only there have the same description.
    """
    # a partial first: from Python 3.14 it is a method descriptor, which `inspect.isroutine` counts as a routine
    if isinstance(source, functools.partial):
        bound = cast("functools.partial[object]", source)
        arguments = [repr(a) for a in bound.args] + [f"{k}={v!r}" for k, v in bound.keywords.items()]
        return f"{describe_callable(bound.func)}({', '.join(arguments)})"
    if inspect.ismethod(source) and not inspect.isclass(source.__self__):  # a classmethod is bound to the class: no state
        owner = _described(source.__self__)
        if owner is not None:
            return f"{owner}.{source.__name__}"
    if inspect.isroutine(source) or hasattr(source, "__qualname__"):
        return _name_of(source)
    return _described(source) or _name_of(source)
