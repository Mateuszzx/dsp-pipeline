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
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from dsp_pipeline.custom import load_algorithms
from dsp_pipeline.data import DataInterface
from dsp_pipeline.files import TimeUnit, find_files, read_data, to_data
from dsp_pipeline.instructions._columnwise import (
    SAMPLE_RATE_KEY,
    check_rate,
    check_rate_matches_time,
    check_step_rate,
    resolve_sample_rate,
)
from dsp_pipeline.instructions.instruction import (
    INSTRUCTION_REGISTER,
    Instruction,
    InstructionType,
    execute_instruction,
)
from dsp_pipeline.instructions.parameters import Positive, check_parameters, with_defaults
from dsp_pipeline.instructions.planning import SignalInfo
from dsp_pipeline.logger import LibraryLogger, collect_messages
from dsp_pipeline.pipeline.missing_rows import restore_missing_rows
from dsp_pipeline.pipeline.parallel import load_operations, operation_sources, ordered_map
from dsp_pipeline.pipeline.pipeline import IPipeline
from dsp_pipeline.pipeline.splitting import split_at_gaps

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


class _Section(BaseModel):
    """Part of a configuration file. Unknown keys are mistakes."""

    model_config = ConfigDict(extra="forbid")


_Names = Annotated[
    list[str],
    BeforeValidator(lambda value: [value] if isinstance(value, str) else value),
]


class _Step(_Section):
    """One of the ``instructions``."""

    operation: str
    type: str | None = None
    columns: _Names | None = None
    kwargs: dict[str, Any] | None = None


class _Source(_Section):
    """The ``data`` section, with the options of ``Pipeline.read``."""

    files: str
    sample_rate: Positive | None = None
    time_unit: TimeUnit = "s"
    time_column: str | None = None
    missing_values: list[float] | None = None
    split_gaps: bool = False
    min_samples: Annotated[int, Field(ge=1)] = 2
    columns: _Names | None = None
    metadata: dict[str, Any] | None = None


class _Config(_Section):
    """A whole configuration file."""

    instructions: Annotated[list[_Step], Field(min_length=1)]
    algorithms: _Names | None = None
    data: _Source | None = None


def _explain_config(error: ValidationError, path: Path) -> str:
    """
    Describe the mistakes in a configuration file.

    Parameters
    ----------
    error : ValidationError
    path : Path

    Returns
    -------
    str
    """
    problems = []
    for detail in error.errors(include_url=False):
        keys = list(detail["loc"])
        model: type[_Section] = _Config
        where = ""
        if keys[:1] == ["instructions"] and len(keys) > 1:
            model, where = _Step, f" in instruction {int(keys[1]) + 1}"
            keys = keys[2:]
        elif keys[:1] == ["data"] and len(keys) > 1:
            model, where = _Source, " in 'data'"
            keys = keys[1:]
        allowed = sorted(model.model_fields)
        name = ".".join(map(str, keys))
        message = detail["msg"].removeprefix("Input ")
        if detail["type"] in ("model_type", "model_attributes_type"):
            section = f"'{name}'" if name else where.removeprefix(" in ") or "The file"
            problems.append(f"{section} must be a mapping with the keys {allowed}")
        elif detail["type"] == "extra_forbidden":
            similar = difflib.get_close_matches(name, allowed, 1)
            hint = f"did you mean '{similar[0]}'?" if similar else f"allowed: {allowed}"
            problems.append(f"Unknown key '{name}'{where}, {hint}")
        elif name == "instructions":
            problems.append("The file must contain a list of 'instructions'")
        elif detail["type"] == "missing":
            problems.append(f"Missing '{name}'{where}")
        else:
            problems.append(f"'{name}'{where} {message}, got {detail['input']!r}")
    return f"'{path}' is not valid: {'; '.join(problems)}"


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
    min_samples: int | None = None
    """Shortest part to keep when splitting the file at gaps. None to not split it."""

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

    def read_parts(self) -> list[DataInterface]:
        """
        Read the file, and split it if that was asked for.

        Returns
        -------
        list[DataInterface]

        Raises
        ------
        PipelineError
            If the file cannot be read or split.
        """
        data = self.read()
        if self.min_samples is None:
            return [data]
        try:
            return split_at_gaps(data, self.min_samples)
        except ValueError as error:
            raise PipelineError(f"Cannot split '{self.path}': {error}") from error


@dataclass(frozen=True)
class _Report:
    """Results of a worker process together with its log messages."""

    results: list[DataInterface | Failure]
    messages: list[tuple[int, str]]


@dataclass(frozen=True)
class _Job:
    """Everything a worker needs to process one item; can be sent to another process."""

    steps: list[Instruction]
    sources: dict[str, tuple[str, str | None]]
    on_error: OnError
    log_level: int | None
    """Level of messages to send back from another process. None in the main program."""

    def __call__(self, item: DataInterface | _File | Failure) -> _Report:
        """
        Process one item, and collect the log messages if this is another process.

        Parameters
        ----------
        item : DataInterface | _File | Failure

        Returns
        -------
        _Report
        """
        if self.log_level is None:
            return _Report(self._process(item), [])
        with collect_messages(self.log_level) as messages:
            results = self._process(item)
        return _Report(results, messages)

    def _process(self, item: DataInterface | _File | Failure) -> list[DataInterface | Failure]:
        """
        Process one item.

        Parameters
        ----------
        item : DataInterface | _File | Failure
            Items that already failed are passed on.

        Returns
        -------
        list[DataInterface | Failure]
            One, or one for each part if the file was split.

        Raises
        ------
        PipelineError
            If an operation cannot be loaded, or the item fails and failures are not skipped.
        """
        if isinstance(item, Failure):
            return [item]
        try:
            load_operations(self.sources)
        except Exception as error:
            raise PipelineError(f"Cannot prepare a worker process: {error}") from error
        pipeline = Pipeline()
        pipeline.instruction_set = self.steps
        path = item.path if isinstance(item, _File) else None
        try:
            # Reading here instead of in the main program makes reading parallel as well.
            parts = item.read_parts() if isinstance(item, _File) else [item]
        except Exception as error:
            if self.on_error == "stop":
                raise
            return [Failure(item.id, path, str(error))]
        results: list[DataInterface | Failure] = []
        for part in parts:
            try:
                results.append(pipeline.process(part))
            except Exception as error:
                if self.on_error == "stop":
                    raise
                results.append(Failure(part.id, path, str(error)))
        return results


def _check_steps(
    steps: list[Instruction],
    data: DataInterface | None = None,
    rate: float | None = None,
) -> None:
    """
    Check that all steps can work, before the first one runs.

    Parameters
    ----------
    steps : list[Instruction]
    data : DataInterface | None
        The data to process. None to check only what does not depend on it.
    rate : float | None
        Sample rate in Hz, if it is known without looking at the data.

    Raises
    ------
    PipelineError
        If a step cannot; the message names it.
    """
    frame = None if data is None else data.time_data
    info = SignalInfo(sample_rate=rate)
    if frame is not None:
        info = SignalInfo(tuple(frame.columns), rate, frame.height)
    unchanged = frame is not None
    subject = "" if data is None else f" for '{data.id}'"
    for number, step in enumerate(steps, start=1):
        operation = INSTRUCTION_REGISTER.get(step.operation)
        params = with_defaults(operation, step.parameters or {})
        if operation is None or params is None:
            # It may change the data in any way.
            info, unchanged = SignalInfo(), False
            continue
        try:
            given = params.get(SAMPLE_RATE_KEY)
            if given is not None and info.sample_rate is not None:
                check_step_rate(given, info.sample_rate)
            elif operation.needs_sample_rate and info.sample_rate is None:
                known = resolve_sample_rate(data, given) if data and unchanged else given
                info = replace(info, sample_rate=known)
            had_rate = info.sample_rate is not None
            info = operation.check_signal(step.columns, params, info)
            if had_rate and info.sample_rate is None:
                unchanged = False  # the new rate is unknown, and not that of the original data
        except (TypeError, ValueError) as error:
            raise PipelineError(
                f"Step {number} ({step.operation}) cannot work{subject}: {error}",
            ) from error


class _Files:
    """Data files that are read one at a time while iterating."""

    def __init__(
        self,
        files: list[Path],
        options: dict[str, Any],
        min_samples: int | None = None,
    ) -> None:
        """
        Remember what to read.

        Parameters
        ----------
        files : list[Path]
        options : dict[str, Any]
            Keyword arguments for ``read_data``.
        min_samples : int | None
            Shortest part to keep when splitting files at gaps. None to not split them.
        """
        self.files = [_File(path, options, min_samples) for path in files]
        self.sample_rate: float | None = options.get(SAMPLE_RATE_KEY)

    def __iter__(self) -> Iterator[DataInterface]:
        """
        Read the files.

        Returns
        -------
        Iterator[DataInterface]
        """
        return (part for file in self.files for part in file.read_parts())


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

        Raises
        ------
        PipelineError
            If the operation does not exist, or its parameters are unknown, missing or invalid.
        """
        _check_operation(operation)
        try:
            params = check_parameters(operation, INSTRUCTION_REGISTER[operation], params)
        except ValueError as error:
            raise PipelineError(str(error)) from error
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

    def read(
        self,
        pattern: str | Path,
        *,
        split_gaps: bool = False,
        min_samples: int = 2,
        **options: Any,
    ) -> Pipeline:
        """
        Choose the files that ``run`` will process.

        Parameters
        ----------
        pattern : str | Path
            File or glob pattern such as ``data/*.csv``.
        split_gaps : bool
            Split each file at long gaps and process the parts separately, see ``split_at_gaps``.
        min_samples : int
            With ``split_gaps``, leave out parts with fewer rows.
        options : Any
            ``sample_rate``, ``time_column``, ``time_unit``, ``missing_values``, ``columns`` and
            ``metadata``, see ``read_data``.

        Returns
        -------
        Pipeline
            The same pipeline, so that calls can be chained.
        """
        self.data_generator = _Files(
            find_files(pattern),
            options,
            min_samples if split_gaps else None,
        )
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
        rate = None
        if isinstance(source, _Files):
            items, rate = source.files, source.sample_rate
        else:
            items = source
        return self._start(items, workers, processes, on_error, rate)

    def process_many(
        self,
        items: Iterable[Any],
        sample_rate: float | None = None,
        time_unit: TimeUnit = "s",
        workers: int = 1,
        processes: bool = False,
        on_error: OnError = "stop",
        time_column: str | None = None,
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
        time_column : str | None
            Name of the column with the time, if it is not ``time``.

        Returns
        -------
        list[DataInterface]
            Results in the order of the items, without the skipped ones.
        """

        options: dict[str, Any] = {
            "sample_rate": sample_rate,
            "time_unit": time_unit,
            "time_column": time_column,
        }

        def convert() -> Iterator[DataInterface | _File | Failure]:
            """Wrap the items one at a time."""
            for number, item in enumerate(items, start=1):
                if isinstance(item, (str, Path)):
                    yield _File(Path(item), options)
                    continue
                try:
                    data = to_data(item, **options)
                except Exception as error:
                    if on_error == "stop":
                        raise
                    name = item.id if isinstance(item, DataInterface) else f"data_{number}"
                    yield Failure(name, None, str(error))
                    continue
                if not isinstance(item, DataInterface):
                    data.id = f"data_{number}"
                yield data

        return list(self._start(convert(), workers, processes, on_error, sample_rate))

    def _start(
        self,
        items: Iterable[DataInterface | _File | Failure],
        workers: int,
        processes: bool,
        on_error: OnError,
        rate: float | None,
    ) -> Iterator[DataInterface]:
        """
        Check the arguments right away, and process the items while iterating.

        Parameters
        ----------
        items : Iterable[DataInterface | _File | Failure]
        workers : int
        processes : bool
        on_error : str
        rate : float | None
            Sample rate in Hz of all items, if it is known already.

        Returns
        -------
        Iterator[DataInterface]

        Raises
        ------
        PipelineError
            If there are no workers, ``on_error`` is unknown, or a step cannot work.
        """
        if workers < 1:
            raise PipelineError(f"At least one worker is needed, got {workers}.")
        if on_error not in ("stop", "skip"):
            raise PipelineError(f"on_error must be 'stop' or 'skip', got '{on_error}'.")
        steps = list(self.instruction_set)
        _check_steps(steps, rate=rate)
        parallel = workers > 1
        sources = operation_sources({s.operation for s in steps}) if parallel and processes else {}
        job = _Job(steps, sources, on_error, log.level if parallel and processes else None)
        items = self._check_paths(items)
        results = ordered_map(job, items, workers, processes) if parallel else map(job, items)
        # A new list for each run, so that an unfinished earlier stream cannot add to it.
        self.failures = []
        kind = "process" if processes and parallel else "thread"
        log.debug(tag, f"Starting {len(steps)} steps with {workers} {kind} worker(s)")
        return self._collect(results, self.failures)

    @staticmethod
    def _collect(
        reports: Iterator[_Report],
        failures: list[Failure],
    ) -> Iterator[DataInterface]:
        """
        Separate results from failures, and explain why worker processes may have died.

        Parameters
        ----------
        reports : Iterator[_Report]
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
            for report in reports:
                log.repeat(report.messages)
                for result in report.results:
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
            split = isinstance(data, _File) and data.min_samples is not None
            if fixed and (seen or split):
                raise PipelineError(
                    f"{fixed} would write every result to the same path; add '{{id}}' to the path.",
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
        time_column: str | None = None,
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
        time_column : str | None
            Name of the column with the time, if it is not ``time``.

        Returns
        -------
        DataInterface

        Raises
        ------
        PipelineError
            If a step fails; the message names the step and the data.
        """
        if isinstance(data, (str, Path)):
            if not Path(data).is_file():
                raise FileNotFoundError(f"Data file '{data}' does not exist.")
            data = _File(Path(data), {}).read()
        result = to_data(data, sample_rate, time_unit, time_column)
        name = result.id
        rate = result.metadata.get(SAMPLE_RATE_KEY)
        if rate is not None and result.time_data is not None:
            try:
                check_rate_matches_time(result, check_rate(rate))
            except (TypeError, ValueError) as error:
                raise PipelineError(f"Cannot use '{name}': {error}") from error

        steps = self.instruction_set
        needed = rate is not None or any(
            step.operation in INSTRUCTION_REGISTER
            and getattr(INSTRUCTION_REGISTER[step.operation], "needs_sample_rate", False)
            for step in steps
        )
        try:
            found = restore_missing_rows(result, rate, needed)
        except ValueError as error:
            raise PipelineError(f"Cannot use '{name}': {error}") from error
        if found:
            log.warning(tag, f"'{name}': {found}")
        _check_steps(steps, result, rate)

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
        try:
            settings = _Config.model_validate(config)
        except ValidationError as error:
            raise PipelineError(_explain_config(error, path)) from None
        for source in settings.algorithms or []:
            try:
                load_algorithms(path.parent / source)
            except Exception as error:
                raise PipelineError(f"Cannot load algorithms from '{source}': {error}") from error

        pipeline = cls()
        for number, step in enumerate(settings.instructions, start=1):
            try:
                pipeline.add(step.operation, *step.columns or [], **step.kwargs or {})
            except PipelineError as error:
                raise PipelineError(f"Instruction {number} in '{path}': {error}") from error
            actual = pipeline.instruction_set[-1].type.value
            if step.type not in (None, actual):
                raise PipelineError(
                    f"Wrong type in instruction {number}: '{step.operation}' is {actual}.",
                )

        if settings.data is not None:
            options = settings.data.model_dump(exclude={"files"}, exclude_unset=True)
            pipeline.read(path.parent / settings.data.files, **options)
        rate = None if settings.data is None else settings.data.sample_rate
        _check_steps(pipeline.instruction_set, rate=rate)
        return pipeline
