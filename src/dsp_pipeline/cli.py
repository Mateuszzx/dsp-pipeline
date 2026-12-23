"""
Command line interface.
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections.abc import Sequence
from pathlib import Path

from dsp_pipeline.files import save_results
from dsp_pipeline.logger import LibraryLogger, Logger
from dsp_pipeline.pipeline import (
    Failure,
    Pipeline,
    PipelineError,
    describe_operation,
    list_operations,
)

log = LibraryLogger()
tag = __name__


def _run(args: argparse.Namespace) -> int:
    """
    Run a pipeline and save its results.

    Parameters
    ----------
    args : argparse.Namespace

    Returns
    -------
    int
        1 if any file failed, otherwise 0.

    Raises
    ------
    ValueError
        If results would overwrite each other.
    """
    pipeline = Pipeline.from_yaml(args.config)
    on_error = "skip" if args.skip_errors else "stop"
    seen: set[str] = set()
    try:
        for result in pipeline.stream(args.workers, args.processes, on_error):
            if result.id in seen:
                raise ValueError(f"Several files are called '{result.id}'; rename them.")
            seen.add(result.id)
            for path in save_results(result, args.output):
                log.info(tag, f"Saved {path}")
    finally:
        if args.skip_errors:
            # Written even if it is empty, so that it never describes an earlier run.
            _save_failures(pipeline.failures, Path(args.output))
    return 1 if pipeline.failures else 0


def _save_failures(failures: list[Failure], folder: Path) -> None:
    """
    Save the list of failed files as ``failures.csv``.

    Parameters
    ----------
    failures : list[Failure]
    folder : Path
    """
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "failures.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "file", "error"])
        writer.writerows([f.id, f.path or "", f.error] for f in failures)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run the command line interface.

    Parameters
    ----------
    argv : Sequence[str] | None
        Arguments; taken from the command line by default.

    Returns
    -------
    int
        Exit code.
    """
    parser = argparse.ArgumentParser(prog="dsp-pipeline", description="Signal analysis pipelines.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run a pipeline from a YAML file")
    run.add_argument("config", help="pipeline configuration file")
    run.add_argument("-o", "--output", default="results", help="folder for CSV results")

    run.add_argument(
        "-w",
        "--workers",
        type=int,
        default=1,
        help="number of files to process at the same time",
    )

    run.add_argument(
        "-p",
        "--processes",
        action="store_true",
        help="use processes instead of threads",
    )

    run.add_argument(
        "-s",
        "--skip-errors",
        action="store_true",
        help="continue if a file fails, and list the failed files in failures.csv",
    )

    run.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="log every step with its duration",
    )

    operations = commands.add_parser("operations", help="list operations or describe one")
    operations.add_argument("name", nargs="?", help="operation to describe")

    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            # Attaches the console and a file in the folder "logs" to all messages of the package.
            Logger(logging.DEBUG if args.verbose else logging.INFO)
            return _run(args)
        if args.name:
            print(describe_operation(args.name))
        else:
            for group, names in list_operations().items():
                print(f"{group}:\n  {', '.join(names)}")
    except (PipelineError, OSError, ValueError) as error:
        log.error(tag, str(error))
        return 1
    return 0
