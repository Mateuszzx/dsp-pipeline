"""
Ready to use pipeline that needs no subclassing.
"""

from __future__ import annotations

import copy
import difflib
import inspect
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from data_analysis.data import DataInterface
from data_analysis.files import find_files, read_data
from data_analysis.instructions.instruction import (
    INSTRUCTION_REGISTER,
    Instruction,
    InstructionType,
    execute_instruction,
)
from data_analysis.pipeline.pipeline import IPipeline


class PipelineError(Exception):
    """A pipeline is configured incorrectly or one of its steps failed."""


def list_operations() -> dict[str, list[str]]:
    """
    List the names of the available operations.

    Returns
    -------
    dict[str, list[str]]
        Operation names grouped by instruction type.
    """
    groups: dict[str, list[str]] = {}
    for name, operation in sorted(INSTRUCTION_REGISTER.items()):
        groups.setdefault(operation.instruction_type.value, []).append(name)
    return groups


def describe_operation(name: str) -> str:
    """
    Describe an operation and its parameters.

    Parameters
    ----------
    name : str

    Returns
    -------
    str
    """
    _check_operation(name)
    return inspect.getdoc(type(INSTRUCTION_REGISTER[name])) or "No description."


def _check_operation(name: str) -> None:
    """
    Check that an operation exists.

    Parameters
    ----------
    name : str

    Raises
    ------
    PipelineError
        If it does not, with a suggestion when the name looks misspelled.
    """
    if name in INSTRUCTION_REGISTER:
        return
    close = difflib.get_close_matches(str(name), INSTRUCTION_REGISTER, n=1)
    hint = f"did you mean '{close[0]}'?" if close else f"available: {sorted(INSTRUCTION_REGISTER)}"
    raise PipelineError(f"Unknown operation '{name}'; {hint}")


def _check_keys(section: Any, allowed: set[str], where: str) -> None:
    """
    Check that a configuration section is a mapping with only known keys.

    Parameters
    ----------
    section : Any
    allowed : set[str]
    where : str
        Name of the section for the error message.

    Raises
    ------
    PipelineError
        If it is not.
    """
    if not isinstance(section, dict):
        raise PipelineError(f"{where} must be a mapping with the keys {sorted(allowed)}.")
    unknown = sorted(str(key) for key in set(section) - allowed)
    if unknown:
        raise PipelineError(f"Unknown keys {unknown} in {where}; allowed: {sorted(allowed)}.")


class _Files:
    """Data files that are read one at a time while iterating."""

    def __init__(self, files: list[Path], options: dict[str, Any]) -> None:
        """
        Remember what to read.

        Parameters
        ----------
        files : list[Path]
        options : dict[str, Any]
            Keyword arguments for ``read_data``.
        """
        self._files = files
        self._options = options

    def __iter__(self) -> Iterator[DataInterface]:
        """
        Read the files.

        Returns
        -------
        Iterator[DataInterface]
        """
        return (read_data(path, **self._options) for path in self._files)


class Pipeline(IPipeline):
    """
    Sequence of operations applied to one or more signals.

    Examples
    --------
    >>> pipeline = Pipeline().add("detrend", "x").add("iir_filter", "x", cutoff=50)
    >>> result = pipeline.process("data/motor.csv")
    >>> results = pipeline.read("data/*.csv").run()
    """

    def __init__(self) -> None:
        """Create a pipeline without data or operations."""
        super().__init__()
        self.instruction_set: list[Instruction] = []

    def add(self, operation: str, /, *columns: str, **params: Any) -> Pipeline:
        """
        Add an operation to the end of the pipeline.

        Parameters
        ----------
        operation : str
            Name of the operation, see ``list_operations()``.
        columns : str
            Columns to process.
        params : Any
            Parameters of the operation, see ``describe_operation(name)``.

        Returns
        -------
        Pipeline
            The same pipeline, so that calls can be chained.
        """
        _check_operation(operation)
        if operation == "detrend":
            # By default detrend only logs failures, which would pass on unprocessed data.
            params.setdefault("strict", True)
        self.instruction_set.append(
            Instruction(
                type=INSTRUCTION_REGISTER[operation].instruction_type,
                operation=operation,
                parameters=params,
                columns=list(columns) or None,
            )
        )
        return self

    def read(self, pattern: str | Path, **options: Any) -> Pipeline:
        """
        Choose the files that ``run`` will process.

        Parameters
        ----------
        pattern : str | Path
            File or glob pattern such as ``data/*.csv``.
        options : Any
            ``sample_rate``, ``columns`` and ``metadata``, see ``read_data``.

        Returns
        -------
        Pipeline
            The same pipeline, so that calls can be chained.
        """
        self.data_generator = _Files(find_files(pattern), options)
        return self

    def run(self) -> list[DataInterface]:
        """
        Process all data chosen with ``read`` or the configuration file.

        Returns
        -------
        list[DataInterface]
            One result per file.

        Raises
        ------
        PipelineError
            If there is no data to process or a step fails.
        """
        source = self.data_generator
        if source is None:
            raise PipelineError("No data to process: call read() first, or use process(data).")
        # Data loaders written for IPipelineBuilder are supported as well.
        items: Iterable[DataInterface] = (
            source.load_data() if hasattr(source, "load_data") else source
        )
        return [self.process(data) for data in items]

    def process(self, data: DataInterface | pl.DataFrame | str | Path) -> DataInterface:
        """
        Process a single signal. The input is not modified.

        Parameters
        ----------
        data : DataInterface | pl.DataFrame | str | Path
            Data to process, or a file to read it from.

        Returns
        -------
        DataInterface

        Raises
        ------
        PipelineError
            If a step fails; the message names the step and the data.
        """
        if isinstance(data, (str, Path)):
            data = read_data(data)
        elif isinstance(data, pl.DataFrame):
            data = DataInterface(id="data", metadata={}, data=data)
        # A shallow copy is enough: data frames are replaced by the operations, never modified.
        result = copy.copy(data)
        result.metadata = dict(data.metadata or {})

        for number, step in enumerate(self.instruction_set, start=1):
            where = f"Step {number} ({step.operation}) failed for '{data.id}'"
            try:
                if step.type is InstructionType.TIMESERIES_OPERATION:
                    self._check_columns(result, step.columns)
                result = execute_instruction(step, result)
            except Exception as error:
                raise PipelineError(f"{where}: {error}") from error
            if not isinstance(result, DataInterface):
                raise PipelineError(f"{where}: the operation did not return any data.")
        return result

    @staticmethod
    def _check_columns(data: DataInterface, columns: list[str] | None) -> None:
        """
        Check that a time operation has existing columns to work on.

        Parameters
        ----------
        data : DataInterface
        columns : list[str] | None

        Raises
        ------
        ValueError
            If it does not.
        """
        available = data.time_data.columns
        if not columns:
            raise ValueError(f"no columns given; available: {available}")
        missing = [col for col in columns if col not in available]
        if missing:
            raise ValueError(f"columns {missing} not found; available: {available}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> Pipeline:
        """
        Create a pipeline from a configuration file.

        Parameters
        ----------
        path : str | Path
            YAML file with a list of ``instructions`` and an optional ``data`` section. Data paths
            are relative to the folder of this file.

        Returns
        -------
        Pipeline

        Raises
        ------
        PipelineError
            If the configuration is not valid.
        """
        path = Path(path)
        with open(path) as file:
            try:
                config = yaml.safe_load(file)
            except yaml.YAMLError as error:
                raise PipelineError(f"'{path}' is not valid YAML: {error}") from error
        _check_keys(config, {"data", "instructions"}, f"'{path}'")
        steps = config.get("instructions")
        if not isinstance(steps, list) or not steps:
            raise PipelineError(f"'{path}' must contain a list of 'instructions'.")

        pipeline = cls()
        for number, step in enumerate(steps, start=1):
            where = f"instruction {number}"
            _check_keys(step, {"type", "operation", "columns", "kwargs"}, where)
            if "operation" not in step:
                raise PipelineError(f"Missing 'operation' in {where}.")
            columns = step.get("columns") or []
            columns = [columns] if isinstance(columns, str) else columns
            kwargs = step.get("kwargs") or {}
            if not isinstance(kwargs, dict):
                raise PipelineError(f"'kwargs' in {where} must be a mapping.")
            pipeline.add(step["operation"], *columns, **kwargs)
            actual = pipeline.instruction_set[-1].type.value
            if step.get("type", actual) != actual:
                raise PipelineError(f"Wrong type in {where}: '{step['operation']}' is {actual}.")

        if config.get("data") is not None:
            options = config["data"]
            _check_keys(options, {"files", "sample_rate", "columns", "metadata"}, "'data'")
            if "files" not in options:
                raise PipelineError("Missing 'files' in 'data'.")
            pattern = path.parent / options["files"]
            pipeline.read(pattern, **{k: v for k, v in options.items() if k != "files"})
        return pipeline
