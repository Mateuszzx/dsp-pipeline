"""
Checks of the parameters of operations, made with Pydantic before any data is processed.

The accepted parameters are read from the signature of the function that does the calculation, so
its type hints are the only place where they are declared.
"""

from __future__ import annotations

import difflib
import inspect
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal, get_type_hints

import numpy as np
import polars as pl
import pywt
from pydantic import (
    AfterValidator,
    BeforeValidator,
    ConfigDict,
    Field,
    PydanticUserError,
    TypeAdapter,
    ValidationError,
)
from scipy import signal

type Parameters = dict[str, inspect.Parameter]


def _to_list(value: Any) -> Any:
    """Turn arrays and Series into lists, which Pydantic understands."""
    return value.to_list() if isinstance(value, pl.Series) else _to_plain(value)


def _to_plain(value: Any) -> Any:
    """Turn NumPy arrays and numbers into plain Python values."""
    return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value


def _check_window(window: Any) -> Any:
    """Check that SciPy knows the window."""
    signal.get_window(window, 8)
    return window


def _check_continuous_wavelet(name: str) -> str:
    """Check that PyWavelets knows the continuous wavelet."""
    pywt.ContinuousWavelet(name)  # ty: ignore[unresolved-attribute]
    return name


def _check_discrete_wavelet(name: str) -> str:
    """Check that PyWavelets knows the discrete wavelet."""
    pywt.Wavelet(name)  # ty: ignore[unresolved-attribute]
    return name


def _check_odd(value: int) -> int:
    """Check that a number is odd."""
    if value % 2 == 0:
        raise ValueError("should be odd")
    return value


Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=1)]
CountOrZero = Annotated[int, Field(ge=0)]
OddCount = Annotated[Count, AfterValidator(_check_odd)]
Numbers = Annotated[list[float], Field(min_length=1), BeforeValidator(_to_list)]
Cutoff = Annotated[Positive | list[Positive], BeforeValidator(_to_list)]
Limits = float | tuple[float | None, float | None]
Band = Literal["lowpass", "highpass", "bandpass", "bandstop"]
Window = Annotated[str | float | tuple[Any, ...], AfterValidator(_check_window)]
ContinuousWavelet = Annotated[str, AfterValidator(_check_continuous_wavelet)]
DiscreteWavelet = Annotated[str, AfterValidator(_check_discrete_wavelet)]


def parameters_of(function: Callable[..., Any], skip: int = 0) -> Parameters:
    """
    Read the parameters of a function, with their type hints resolved.

    Parameters
    ----------
    function : Callable
    skip : int
        Number of leading parameters to leave out, such as the signal itself.

    Returns
    -------
    Parameters
    """
    try:
        hints = get_type_hints(function, include_extras=True)
    except Exception:  # hints may name things that only exist for type checkers
        hints = {}
    unnamed = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_POSITIONAL)
    return {
        parameter.name: parameter.replace(annotation=hints.get(parameter.name, Any))
        for parameter in list(inspect.signature(function).parameters.values())[skip:]
        if parameter.kind not in unnamed
    }


def _sample_rate(*, sample_rate: Positive | None = None) -> None:
    """Declare the parameter that all operations on columns accept."""


def _suffix(*, suffix: str | None = None) -> None:
    """Declare the parameter of operations that can keep the original column."""


SAMPLE_RATE_OPTION = parameters_of(_sample_rate)
SUFFIX_OPTION = parameters_of(_suffix)


def check_parameters(name: str, operation: Any, params: Mapping[str, Any]) -> dict[str, Any]:
    """
    Check the parameters of an operation, without looking at any data.

    Parameters
    ----------
    name : str
        Name of the operation for the error message.
    operation : Any
        The registered operation. If it does not declare its parameters, all are accepted.
    params : Mapping[str, Any]

    Returns
    -------
    dict[str, Any]
        The given parameters, converted to the declared types.

    Raises
    ------
    ValueError
        If any are unknown, missing or invalid. The message lists all problems.
    """
    declare = getattr(operation, "accepted_parameters", None)
    accepted: Parameters | None = declare() if declare else None
    if accepted is None:
        return dict(params)

    names = [n for n, p in accepted.items() if p.kind is not inspect.Parameter.VAR_KEYWORD]
    open_ended = len(names) < len(accepted)
    checked: dict[str, Any] = {}
    problems: list[str] = []
    suggested: set[str] = set()
    for key, value in params.items():
        if key in names:
            try:
                checked[key] = _convert(accepted[key], value)
            except ValueError as error:
                problems.append(f"'{key}' {error}")
        elif open_ended:
            checked[key] = value
        else:
            similar = difflib.get_close_matches(key, [n for n in names if n not in params], 1)
            suggested.update(similar)
            hint = f"did you mean '{similar[0]}'?" if similar else f"available: {sorted(names)}"
            problems.append(f"unknown parameter '{key}', {hint}")
    problems += [
        f"missing parameter '{key}'"
        for key in names
        if accepted[key].default is inspect.Parameter.empty
        and key not in params
        and key not in suggested
    ]
    if not problems:
        defaults = {key: accepted[key].default for key in names if key not in checked}
        try:
            operation.check_combination(defaults | checked)
        except ValueError as error:
            problems.append(str(error))
    if problems:
        raise ValueError(f"{name}: {'; '.join(problems)}")
    return checked


def with_defaults(operation: Any, params: Mapping[str, Any]) -> dict[str, Any] | None:
    """
    Add the default values to the parameters of an operation.

    Parameters
    ----------
    operation : Any
    params : Mapping[str, Any]

    Returns
    -------
    dict[str, Any] | None
        None if the operation does not declare its parameters, or a required one is missing.
    """
    declare = getattr(operation, "accepted_parameters", None)
    accepted: Parameters | None = declare() if declare else None
    if accepted is None:
        return None
    complete = {
        name: parameter.default
        for name, parameter in accepted.items()
        if parameter.kind is not inspect.Parameter.VAR_KEYWORD
    } | dict(params)
    return None if inspect.Parameter.empty in complete.values() else complete


def _convert(parameter: inspect.Parameter, value: Any) -> Any:
    """
    Check one value and convert it to the declared type.

    Parameters
    ----------
    parameter : inspect.Parameter
    value : Any

    Returns
    -------
    Any

    Raises
    ------
    ValueError
        If the value is not valid.
    """
    if parameter.annotation is Any or (value is None and parameter.default is None):
        return value
    try:
        adapter = _adapter(parameter.annotation)
    except Exception:  # Pydantic cannot check every type that a custom algorithm may use
        return value
    try:
        return adapter.validate_python(
            _to_plain(value) if isinstance(value, np.generic) else value,
        )
    except ValidationError as error:
        raise ValueError(f"{explain(error)}, got {value!r}") from None


def _adapter(annotation: Any) -> TypeAdapter[Any]:
    """
    Prepare the check of a type.

    Parameters
    ----------
    annotation : Any

    Returns
    -------
    TypeAdapter
    """
    try:
        return TypeAdapter(annotation, config=ConfigDict(arbitrary_types_allowed=True))
    except PydanticUserError:  # dataclasses and models bring their own configuration
        return TypeAdapter(annotation)


def explain(error: ValidationError) -> str:
    """
    Describe what is wrong with a value in one phrase, such as "should be greater than 0".

    Parameters
    ----------
    error : ValidationError

    Returns
    -------
    str
    """
    details = error.errors(include_url=False)
    # A value of one type in a union also fails for the other types, which is not helpful.
    relevant = [d for d in details if not d["type"].endswith(("_type", "_parsing"))] or details
    messages = [d["msg"].removeprefix("Value error, ") for d in relevant]
    phrases = dict.fromkeys(m.removeprefix("Input should be ") for m in messages)
    if all(m.startswith("Input should be ") for m in messages):
        return f"should be {' or '.join(phrases)}"
    text = "; ".join(dict.fromkeys(messages))
    return text if text.startswith("should ") else f"is not valid: {text}"


def check_segments(params: Mapping[str, Any]) -> None:
    """
    Check that segments overlap by less than their length.

    Parameters
    ----------
    params : Mapping[str, Any]

    Raises
    ------
    ValueError
        If they do not.
    """
    if params["noverlap"] is not None and params["noverlap"] >= params["nperseg"]:
        raise ValueError(
            f"'noverlap' ({params['noverlap']}) should be less than "
            f"'nperseg' ({params['nperseg']})",
        )


def check_band(params: Mapping[str, Any]) -> None:
    """
    Check that the number and order of the cutoff frequencies fit the kind of filter.

    Parameters
    ----------
    params : Mapping[str, Any]

    Raises
    ------
    ValueError
        If they do not.
    """
    cutoff, btype = params["cutoff"], params["btype"]
    values = cutoff if isinstance(cutoff, list) else [cutoff]
    expected = 2 if btype in ("bandpass", "bandstop") else 1
    if len(values) != expected:
        count = "two frequencies" if expected == 2 else "one frequency"
        raise ValueError(f"'cutoff' should be {count} for btype '{btype}', got {cutoff!r}")
    if expected == 2 and values[0] >= values[1]:
        raise ValueError(f"'cutoff' should be [low, high], got {cutoff!r}")
