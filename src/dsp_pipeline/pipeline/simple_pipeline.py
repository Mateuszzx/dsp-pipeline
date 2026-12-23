"""
Ready to use pipeline that needs no subclassing.
"""

from __future__ import annotations

import difflib
import inspect
import time
from collections.abc import Iterable, Iterator
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import yaml

from dsp_pipeline.custom import load_algorithms
from dsp_pipeline.data import DataInterface
from dsp_pipeline.files import TimeUnit, find_files, read_data, to_data
from dsp_pipeline.instructions._columnwise import (
    SAMPLE_RATE_KEY,
    check_rate,
    check_rate_matches_time,
)
from dsp_pipeline.instructions.instruction import (
    INSTRUCTION_REGISTER,
    Instruction,
    InstructionType,
    execute_instruction,
)
from dsp_pipeline.logger import LibraryLogger
from dsp_pipeline.pipeline.parallel import load_operations, operation_sources, ordered_map
from dsp_pipeline.pipeline.pipeline import IPipeline

log = LibraryLogger()
tag = __name__

OnError = Literal["stop", "skip"]
_WRITERS = (InstructionType.VISUALIZATION, InstructionType.EXPORT)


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


@dataclass(frozen=True)
class Failure:
    """An item that could not be processed."""

    id: str
    """Name of the data."""
    path: Path | None
    """File it came from, or None for data in memory."""
    error: str
    """What went wrong."""


@dataclass(frozen=True)
class _File:
    """A data file that has not been read yet."""

    path: Path
    options: dict[str, Any]

    @property
    def id(self) -> str:
        """
        Id that the data will have.

        Returns
        -------
        str
        """
        return self.path.stem

    def read(self) -> DataInterface:
        """
        Read the file.

        Returns
        -------
        DataInterface

        Raises
        ------
        PipelineError
            If the file cannot be read; the message names the file.
        """
        try:
            return read_data(self.path, **self.options)
        except Exception as error:
            raise PipelineError(f"Cannot read '{self.path}': {error}") from error


@dataclass(frozen=True)
class _Job:
    """Everything a worker needs to process one item; can be sent to another process."""

    steps: list[Instruction]
    sources: dict[str, tuple[str, str | None]]
    on_error: OnError

    def __call__(self, item: DataInterface | _File | Failure) -> DataInterface | Failure:
        """
        Process one item.

        Parameters
        ----------
        item : DataInterface | _File | Failure
            Items that already failed are passed on.

        Returns
        -------
        DataInterface | Failure

        Raises
        ------
        PipelineError
            If an operation cannot be loaded, or the item fails and failures are not skipped.
        """
        if isinstance(item, Failure):
            return item
        try:
            load_operations(self.sources)
        except Exception as error:
            raise PipelineError(f"Cannot prepare a worker process: {error}") from error
        pipeline = Pipeline()
        pipeline.instruction_set = self.steps
        try:
            # Reading here instead of in the main program makes reading parallel as well.
            return pipeline.process(item.read() if isinstance(item, _File) else item)
        except Exception as error:
            if self.on_error == "stop":
                raise
            path = item.path if isinstance(item, _File) else None
            return Failure(item.id, path, str(error))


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
        self.files = [_File(path, options) for path in files]

    def __iter__(self) -> Iterator[DataInterface]:
        """
        Read the files.

        Returns
        -------
        Iterator[DataInterface]
        """
        return (file.read() for file in self.files)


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
        self.failures: list[Failure] = []
        """Items skipped in the latest run with ``on_error="skip"``."""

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
            ),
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
            ``sample_rate``, ``time_unit``, ``columns`` and ``metadata``, see ``read_data``.

        Returns
        -------
        Pipeline
            The same pipeline, so that calls can be chained.
        """
        self.data_generator = _Files(find_files(pattern), options)
        return self

    def run(
        self,
        workers: int = 1,
        processes: bool = False,
        on_error: OnError = "stop",
    ) -> list[DataInterface]:
        """
        Process all data chosen with ``read`` or the configuration file.

        All results are kept in memory; use ``stream`` if there are too many for that.

        Parameters
        ----------
        workers : int
            Number of files to process at the same time.
        processes : bool
            Use processes instead of threads, see ``stream``.
        on_error : str
            "stop" raises an error at the first item that fails. "skip" continues with the others
            and lists the failed ones in ``failures``.

        Returns
        -------
        list[DataInterface]
            One result per file, without the skipped ones.
        """
        return list(self.stream(workers, processes, on_error))

    def stream(
        self,
        workers: int = 1,
        processes: bool = False,
        on_error: OnError = "stop",
    ) -> Iterator[DataInterface]:
        """
        Process the data like ``run``, but give the results one by one to save memory.

        Parameters
        ----------
        workers : int
            Number of files to process at the same time.
        processes : bool
            Use processes instead of threads. Threads start at once and suit filters and ``fft``.
            Processes also speed up ``welch``, ``medfilt``, plots and your own Python code, but
            take a moment to start. Scripts that use them need ``if __name__ == "__main__":``.
        on_error : str
            "stop" raises an error at the first item that fails. "skip" continues with the others
            and lists the failed ones in ``failures``.

        Returns
        -------
        Iterator[DataInterface]
            Results in the order of the files, without the skipped ones.

        Raises
        ------
        PipelineError
            If there is no data to process or a step fails.
        """
        source = self.data_generator
        if source is None:
            raise PipelineError("No data to process: call read() first, or use process(data).")
        items: Iterable[DataInterface | _File]
        if isinstance(source, _Files):
            items = source.files
        else:
            # Data loaders written for IPipelineBuilder are supported as well.
            items = source.load_data() if hasattr(source, "load_data") else source
        return self._start(items, workers, processes, on_error)

    def process_many(
        self,
        items: Iterable[Any],
        sample_rate: float | None = None,
        time_unit: TimeUnit = "s",
        workers: int = 1,
        processes: bool = False,
        on_error: OnError = "stop",
    ) -> list[DataInterface]:
        """
        Process several signals that are already in memory.

        Parameters
        ----------
        items : Iterable[Any]
            Anything that ``process`` accepts. Items without an id are called data_1, data_2, ...
        sample_rate : float | None
            Sample rate in Hz of all items, if they have no ``time`` column.
        time_unit : str
            Unit of a numeric ``time`` column: "s", "ms", "us" or "ns".
        workers : int
            Number of items to process at the same time.
        processes : bool
            Use processes instead of threads, see ``stream``.
        on_error : str
            "stop" raises an error at the first item that fails. "skip" continues with the others
            and lists the failed ones in ``failures``.

        Returns
        -------
        list[DataInterface]
            Results in the order of the items, without the skipped ones.
        """

        def convert() -> Iterator[DataInterface | _File | Failure]:
            """Wrap the items one at a time."""
            for number, item in enumerate(items, start=1):
                if isinstance(item, (str, Path)):
                    yield _File(Path(item), {"sample_rate": sample_rate, "time_unit": time_unit})
                    continue
                try:
                    data = to_data(item, sample_rate, time_unit)
                except Exception as error:
                    if on_error == "stop":
                        raise
                    name = item.id if isinstance(item, DataInterface) else f"data_{number}"
                    yield Failure(name, None, str(error))
                    continue
                if not isinstance(item, DataInterface):
                    data.id = f"data_{number}"
                yield data

        return list(self._start(convert(), workers, processes, on_error))

    def _start(
        self,
        items: Iterable[DataInterface | _File | Failure],
        workers: int,
        processes: bool,
        on_error: OnError,
    ) -> Iterator[DataInterface]:
        """
        Check the arguments right away, and process the items while iterating.

        Parameters
        ----------
        items : Iterable[DataInterface | _File | Failure]
        workers : int
        processes : bool
        on_error : str

        Returns
        -------
        Iterator[DataInterface]

        Raises
        ------
        PipelineError
            If there are no workers or ``on_error`` is unknown.
        """
        if workers < 1:
            raise PipelineError(f"At least one worker is needed, got {workers}.")
        if on_error not in ("stop", "skip"):
            raise PipelineError(f"on_error must be 'stop' or 'skip', got '{on_error}'.")
        steps = list(self.instruction_set)
        parallel = workers > 1
        sources = operation_sources({s.operation for s in steps}) if parallel and processes else {}
        job = _Job(steps, sources, on_error)
        items = self._check_paths(items)
        results = ordered_map(job, items, workers, processes) if parallel else map(job, items)
        # A new list for each run, so that an unfinished earlier stream cannot add to it.
        self.failures = []
        kind = "process" if processes and parallel else "thread"
        log.debug(tag, f"Starting {len(steps)} steps with {workers} {kind} worker(s)")
        return self._collect(results, self.failures)

    @staticmethod
    def _collect(
        results: Iterator[DataInterface | Failure],
        failures: list[Failure],
    ) -> Iterator[DataInterface]:
        """
        Separate results from failures, and explain why worker processes may have died.

        Parameters
        ----------
        results : Iterator[DataInterface | Failure]
        failures : list[Failure]
            Failures are added to this list.

        Returns
        -------
        Iterator[DataInterface]

        Raises
        ------
        PipelineError
            If a worker process stopped unexpectedly.
        """
        done = 0
        try:
            for result in results:
                if isinstance(result, Failure):
                    failures.append(result)
                    log.warning(tag, f"Skipped '{result.id}': {result.error}")
                else:
                    done += 1
                    log.info(tag, f"Processed '{result.id}'")
                    yield result
            log.info(tag, f"Finished: {done} processed, {len(failures)} failed")
        except BrokenProcessPool as error:
            raise PipelineError(
                "A worker process stopped unexpectedly. In a script, put the code that runs the "
                "pipeline under 'if __name__ == \"__main__\":'. Otherwise it may have run out of "
                "memory; use fewer workers.",
            ) from error

    def _check_paths(
        self,
        items: Iterable[DataInterface | _File | Failure],
    ) -> Iterator[DataInterface | _File | Failure]:
        """
        Pass data through, but stop before a second item overwrites the files of the first.

        Parameters
        ----------
        items : Iterable[DataInterface | _File | Failure]

        Returns
        -------
        Iterator[DataInterface | _File | Failure]

        Raises
        ------
        PipelineError
            If a step writes several items to the same file.
        """
        writers = [s for s in self.instruction_set if s.type in _WRITERS and "path" in s.parameters]
        fixed = [s.operation for s in writers if "{id}" not in str(s.parameters["path"])]
        seen: set[str] = set()
        for data in items:
            if seen and fixed:
                raise PipelineError(
                    f"{fixed} would write every file to the same path; add '{{id}}' to the path.",
                )
            if writers and data.id in seen:
                raise PipelineError(f"Several files are called '{data.id}'; rename them.")
            seen.add(data.id)
            yield data

    def process(
        self,
        data: Any,
        sample_rate: float | None = None,
        time_unit: TimeUnit = "s",
    ) -> DataInterface:
        """
        Process a single signal. The input is not modified.

        Parameters
        ----------
        data : Any
            Path of a file, DataInterface, Polars or Pandas DataFrame, mapping of column names to
            values, or a one-dimensional array, which becomes the column ``x``.
        sample_rate : float | None
            Sample rate in Hz. Not needed if there is a ``time`` column in seconds.
        time_unit : str
            Unit of a numeric ``time`` column: "s", "ms", "us" or "ns".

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
        result = to_data(data, sample_rate, time_unit)
        name = result.id
        rate = result.metadata.get(SAMPLE_RATE_KEY)
        if rate is not None and result.time_data is not None:
            try:
                check_rate_matches_time(result, check_rate(rate))
            except (TypeError, ValueError) as error:
                raise PipelineError(f"Cannot use '{name}': {error}") from error

        for number, step in enumerate(self.instruction_set, start=1):
            where = f"Step {number} ({step.operation}) failed for '{name}'"
            started = time.perf_counter()
            try:
                if step.type is InstructionType.TIMESERIES_OPERATION:
                    self._check_columns(result, step.columns)
                if step.type in _WRITERS and "path" in step.parameters:
                    file = str(step.parameters["path"]).replace("{id}", name)
                    step = replace(step, parameters={**step.parameters, "path": file})
                result = execute_instruction(step, result)
            except Exception as error:
                raise PipelineError(f"{where}: {error}") from error
            if not isinstance(result, DataInterface):
                raise PipelineError(f"{where}: the operation did not return any data.")
            duration = (time.perf_counter() - started) * 1000
            log.debug(tag, f"Step {number} ({step.operation}) on '{name}' took {duration:.1f} ms")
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
            YAML file with a list of ``instructions``, and optionally ``data`` to process and
            ``algorithms``, Python files with your own operations. These files are executed, so
            only use configurations you trust. Paths are relative to the folder of this file.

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
        _check_keys(config, {"algorithms", "data", "instructions"}, f"'{path}'")
        sources = config.get("algorithms") or []
        for source in [sources] if isinstance(sources, str) else sources:
            try:
                load_algorithms(path.parent / source)
            except Exception as error:
                raise PipelineError(f"Cannot load algorithms from '{source}': {error}") from error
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
            _check_keys(
                options,
                {"files", "sample_rate", "time_unit", "columns", "metadata"},
                "'data'",
            )
            if "files" not in options:
                raise PipelineError("Missing 'files' in 'data'.")
            pattern = path.parent / options["files"]
            pipeline.read(pattern, **{k: v for k, v in options.items() if k != "files"})
        return pipeline
