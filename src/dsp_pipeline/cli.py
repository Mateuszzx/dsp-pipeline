"""
Command line interface.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from dsp_pipeline.files import save_results
from dsp_pipeline.pipeline import (
    Pipeline,
    PipelineError,
    describe_operation,
    list_operations,
)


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

    operations = commands.add_parser("operations", help="list operations or describe one")
    operations.add_argument("name", nargs="?", help="operation to describe")

    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            seen: set[str] = set()
            for result in Pipeline.from_yaml(args.config).stream(args.workers, args.processes):
                if result.id in seen:
                    raise ValueError(f"Several files are called '{result.id}'; rename them.")
                seen.add(result.id)
                for path in save_results(result, args.output):
                    print(path)
        elif args.name:
            print(describe_operation(args.name))
        else:
            for group, names in list_operations().items():
                print(f"{group}:\n  {', '.join(names)}")
    except (PipelineError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
