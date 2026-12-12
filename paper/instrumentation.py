"""Measure Python control flow in a private namespace without replacing production dispatchers."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import inspect
from types import FunctionType


def python_function(dispatcher: object) -> FunctionType:
    """Recover a Python function from a callable or Numba dispatcher."""
    if not callable(dispatcher):
        raise TypeError("Numerical instrumentation requires a callable")
    function = inspect.unwrap(dispatcher)
    if not isinstance(function, FunctionType):
        raise TypeError("Numerical instrumentation requires a Python function")
    return function


def copy_python_function(dispatcher: object, overrides: Mapping[str, object]) -> FunctionType:
    """Copy a function with selected globals replaced in its own namespace."""
    original = python_function(dispatcher)
    namespace = original.__globals__ | dict(overrides)
    copied = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    copied.__kwdefaults__ = original.__kwdefaults__
    return copied


@dataclass
class CallCounter:
    """Count calls to one real dependency while preserving its return value."""

    target: Callable[..., object]
    calls: int = 0

    def __call__(self, *args: object, **kwargs: object) -> object:
        self.calls += 1
        return self.target(*args, **kwargs)


def counted_turn_solver(adapter: Callable[..., tuple[bool, float, float]]) -> tuple[FunctionType, CallCounter]:
    """Count fixed-time samples in a private copy of the prepared solver.

    The adapter still converts the legacy inputs. Sample geometry and all
    other numerical helpers use their production dispatchers.
    """
    original = python_function(adapter)
    solver = python_function(original.__globals__["_solve_turns"])
    target = solver.__globals__["_sample_relative_hull_at_time"]
    if not callable(target):
        raise TypeError("Cannot count a non-callable sampling function")
    counter = CallCounter(target)
    counted = copy_python_function(solver, {"_sample_relative_hull_at_time": counter})
    return copy_python_function(original, {"_solve_turns": counted}), counter
