"""
Turn ordinary functions into pipeline operations.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import inspect
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from dsp_pipeline.instructions import instruction
from dsp_pipeline.instructions._columnwise import SAMPLE_RATE_KEY, ColumnAnalysis
from dsp_pipeline.instructions.frequency_analysis import FrequencyOperation
from dsp_pipeline.instructions.parameters import SAMPLE_RATE_OPTION, SUFFIX_OPTION, parameters_of
from dsp_pipeline.instructions.statistic_analysis import ColumnStatistic
from dsp_pipeline.instructions.time_frequency_analysis import TimeFrequencyOperation
from dsp_pipeline.instructions.time_operations import ColumnTransform

Kind = Literal["signal", "statistic", "frequency", "time_frequency"]

_ANALYSES: dict[str, tuple[type, str, list[str]]] = {
    "frequency": (FrequencyOperation, "frequency_data", ["frequency"]),
    "time_frequency": (TimeFrequencyOperation, "time_frequency_data", ["time", "frequency"]),
}


def algorithm[F: Callable[..., Any]](
    kind: Kind = "signal",
    *,
    name: str | None = None,
) -> Callable[[F], F]:
    """
    Make a function available as a pipeline operation.

    The function gets one signal as a NumPy array, followed by its parameters as keyword
    arguments. If it has a parameter called ``sample_rate``, that is filled in automatically, in
    Hz. The function itself is unchanged and can still be called directly.

    Parameters
    ----------
    kind : str
        What the function returns:

        - "signal": an array with the length of the input. It replaces the column, or goes to a
          new column if the step has a ``suffix``.
        - "statistic": a single number.
        - "frequency": a mapping or DataFrame with ``frequency`` and one or more value columns.
        - "time_frequency": the same with ``time`` and ``frequency``.
    name : str | None
        Name of the operation. Default is the name of the function.

    Returns
    -------
    Callable
        Decorator.

    Examples
    --------
    >>> @algorithm()
    ... def clip(x, *, limit):
    ...     return np.clip(x, -limit, limit)
    >>> pipeline = Pipeline().add("clip", "x", limit=2)
    """
    if callable(kind):
        raise TypeError("Use @algorithm() with parentheses.")
    if kind not in ("signal", "statistic", *_ANALYSES):
        raise ValueError(
            f"Unknown kind '{kind}'; use signal, statistic, or {', '.join(_ANALYSES)}.",
        )

    def decorator(function: F) -> F:
        """Register the function and return it unchanged."""
        _register(function, kind, name or getattr(function, "__name__", ""))
        return function

    return decorator


def _register(function: Callable[..., Any], kind: Kind, name: str) -> None:
    """
    Register an operation that calls the function.

    Parameters
    ----------
    function : Callable
    kind : Kind
    name : str

    Raises
    ------
    ValueError
        If the function uses a reserved parameter name, or another operation has the same name.
    """
    parameters = inspect.signature(function).parameters
    if kind == "signal" and "suffix" in parameters:
        raise ValueError(f"Algorithm '{name}' cannot have a parameter 'suffix'; it is reserved.")

    @functools.wraps(function)
    def call(x: np.ndarray, **params: Any) -> Any:
        """Call the function with its own copy of the signal, so that it may modify it."""
        return function(x.copy(), **params)

    def transform(x: np.ndarray, **params: Any) -> np.ndarray:
        """Call the function and check that it returned a signal."""
        values = np.asarray(call(x, **params))
        if values.shape != x.shape:
            raise ValueError(f"'{name}' must return shape {x.shape}, got {values.shape}.")
        return values

    def analyze(x: np.ndarray, sample_rate: float, start: float, **params: Any) -> pl.DataFrame:
        """Call the function and check that it returned a table with the key columns."""
        if SAMPLE_RATE_KEY in parameters:
            params[SAMPLE_RATE_KEY] = sample_rate
        table = pl.DataFrame(call(x, **params))
        keys = _ANALYSES[kind][2]
        if not set(keys) < set(table.columns):
            raise ValueError(f"'{name}' must return the columns {keys} and at least one value.")
        if "time" in keys:
            table = table.with_columns(pl.col("time") + start)
        return table.with_columns(pl.col(keys).cast(pl.Float64))

    accepted = parameters_of(function, skip=1) | SAMPLE_RATE_OPTION
    if kind == "signal":
        accepted |= SUFFIX_OPTION
    attributes: dict[str, Any] = {
        "accepted_parameters": lambda self: accepted,
        "instruction_name": name,
        "source": (function.__module__, getattr(function, "__qualname__", name)),
        "needs_sample_rate": SAMPLE_RATE_KEY in parameters or kind in _ANALYSES,
        "__doc__": f"{name}{inspect.signature(function)}\n\n{inspect.getdoc(function) or ''}",
        "__module__": function.__module__,
    }
    bases: tuple[type, ...]
    if kind == "signal":
        bases = (ColumnTransform,)
        attributes["_transform"] = staticmethod(transform)
    elif kind == "statistic":
        bases = (ColumnStatistic,)
        attributes["_reduce"] = staticmethod(call)
    else:
        base, result, keys = _ANALYSES[kind]
        bases = (ColumnAnalysis, base)
        attributes |= {
            "_analyze": staticmethod(analyze),
            "result_attribute": result,
            "result_keys": keys,
        }

    # Running a notebook cell or loading a file again replaces the earlier version.
    existing = instruction.INSTRUCTION_REGISTER.get(name)
    if existing is not None and getattr(existing, "source", None) == attributes["source"]:
        del instruction.INSTRUCTION_REGISTER[name]
    instruction.register_instruction(type(name, bases, attributes))


def load_algorithms(path: str | Path) -> None:
    """
    Run a Python file that defines algorithms, which makes them available in pipelines.

    Parameters
    ----------
    path : str | Path

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Algorithm file '{path}' does not exist.")
    digest = hashlib.sha256(str(path).encode()).hexdigest()[:8]
    module_name = f"_dsp_pipeline_{path.stem}_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"'{path}' is not a Python file.")
    module = importlib.util.module_from_spec(spec)
    # Dataclasses and pickling look modules up by name.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[module_name]
        raise
