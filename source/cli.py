"""Command-line entry point for the InduSense medallion orchestrators.

Wraps the bronze/silver/gold orchestrators behind a single command with one
sub-command per layer, plus ``all`` to run the whole pipeline end to end.

Usage::

    uv run python -m source.cli bronze
    uv run python -m source.cli silver [--batch UUID | --all]
    uv run python -m source.cli gold   [--batch UUID | --all]
    uv run python -m source.cli all    [--all]
"""

from __future__ import annotations

import argparse
import uuid

from source import gold_orchestrator as gold
from source import orchestrator as bronze
from source import silver_orchestrator as silver


def _batch_argv(args: argparse.Namespace) -> list[str]:
    """Rebuild the ``--batch/--all`` argv that silver/gold's main() expects."""
    if args.all:
        return ["--all"]
    if args.batch:
        return ["--batch", str(args.batch)]
    return []


def _add_batch_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--batch",
        type=uuid.UUID,
        metavar="UUID",
        help="ingestion_batch_id to process (default: the most recent batch)",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="process every batch instead of a single one",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="indusense",
        description="Run the InduSense medallion orchestrators (bronze/silver/gold).",
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    sub.add_parser("bronze", help="ingest the CSV files into the bronze tables")
    _add_batch_options(
        sub.add_parser("silver", help="promote bronze rows to the silver tables")
    )
    _add_batch_options(
        sub.add_parser("gold", help="build the gold_machine_hourly table")
    )

    p_all = sub.add_parser("all", help="run bronze -> silver -> gold end to end")
    p_all.add_argument(
        "--all",
        action="store_true",
        help="in the silver/gold steps, process every batch instead of only "
        "the batch just ingested",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.stage == "bronze":
        bronze.main()
    elif args.stage == "silver":
        silver.main(_batch_argv(args))
    elif args.stage == "gold":
        gold.main(_batch_argv(args))
    elif args.stage == "all":
        # silver/gold default to the latest batch, i.e. the one bronze just
        # created; --all widens them to every batch instead.
        passthrough = ["--all"] if args.all else []
        bronze.main()
        silver.main(passthrough)
        gold.main(passthrough)


if __name__ == "__main__":
    main()
