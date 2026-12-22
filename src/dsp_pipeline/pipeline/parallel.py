"""
Parallel execution of a function over many items, in threads or processes.
"""

from __future__ import annotations

import importlib
import multiprocessing
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from dsp_pipeline.custom import load_algorithms
from dsp_pipeline.instructions.instruction import INSTRUCTION_REGISTER


def ordered_map[T, R](
    function: Callable[[T], R],
    items: Iterable[T],
    workers: int,
    processes: bool,
) -> Iterator[R]:
    """
    Apply a function to items in parallel and give the results in order.

    At most ``2 * workers`` items are in progress or waiting to be collected, so that neither all
    inputs nor all results have to fit in memory.

    Parameters
    ----------
    function : Callable
        Must be picklable if processes are used, like the items and results.
    items : Iterable
    workers : int
    processes : bool
        Use processes instead of threads.

    Returns
    -------
    Iterator
    """
    executor: Executor
    if processes:
        # Forking a program that already runs threads, as Polars does, can hang.
        context = multiprocessing.get_context("spawn")
        executor = ProcessPoolExecutor(workers, mp_context=context)
    else:
        executor = ThreadPoolExecutor(workers)
    pending: deque[Future[R]] = deque()
    with executor:
        try:
            for item in items:
                pending.append(executor.submit(function, item))
                if len(pending) >= 2 * workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def operation_sources(names: Iterable[str]) -> dict[str, tuple[str, str | None]]:
    """
    Find where operations are defined, so that another process can load them.

    Parameters
    ----------
    names : Iterable[str]

    Returns
    -------
    dict[str, tuple[str, str | None]]
        Module name for each operation, and the file if it came from ``load_algorithms``.
    """
    sources: dict[str, tuple[str, str | None]] = {}
    for name in names:
        module = type(INSTRUCTION_REGISTER[name]).__module__
        loaded_file = module.startswith("_dsp_pipeline_")
        sources[name] = (module, sys.modules[module].__file__ if loaded_file else None)
    return sources


def load_operations(sources: dict[str, tuple[str, str | None]]) -> None:
    """
    Make operations available in this process.

    Parameters
    ----------
    sources : dict[str, tuple[str, str | None]]
        Result of ``operation_sources`` in the main process.

    Raises
    ------
    ValueError
        If an operation cannot be loaded.
    """
    for name, (module, file) in sources.items():
        if name in INSTRUCTION_REGISTER:
            continue
        if file is not None:
            load_algorithms(Path(file))
        elif module != "__main__":
            importlib.import_module(module)
        if name not in INSTRUCTION_REGISTER:
            raise ValueError(
                f"operation '{name}' is not available in worker processes; define it at the top "
                "level of a .py file, not in a notebook or inside a function",
            )
