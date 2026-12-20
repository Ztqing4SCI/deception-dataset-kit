#!/usr/bin/env python3
"""Unified CLI entrypoint: `python . <download|convert|split> <dataset>`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from datasets.registry import DATASETS


__version__ = "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python .",
        description="Deception Dataset Kit: download, convert, and split deception detection datasets.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"deception-dataset-kit {__version__}",
    )
    action_subparsers = parser.add_subparsers(
        dest="action",
        required=True,
        metavar="{download,convert,split}",
    )

    download_parser = action_subparsers.add_parser(
        "download",
        help="Download source videos and cut clips for supported datasets.",
        description="Download source videos and cut clips for supported datasets.",
    )
    download_datasets = download_parser.add_subparsers(
        dest="dataset",
        required=True,
        metavar="DATASET",
    )
    for spec in DATASETS.values():
        if spec.add_download_args is None or spec.run_download is None:
            continue
        sub = download_datasets.add_parser(
            spec.name,
            help=f"Download and cut {spec.display_name} media.",
            description=f"Download and cut {spec.display_name} source media.",
        )
        spec.add_download_args(sub)
        sub.set_defaults(_handler=spec.run_download)

    convert_parser = action_subparsers.add_parser(
        "convert",
        help="Convert a source dataset into the unified crop layout.",
        description="Convert a source dataset into visual/, audio/, and JSON annotations.",
    )
    convert_datasets = convert_parser.add_subparsers(
        dest="dataset",
        required=True,
        metavar="DATASET",
    )
    for spec in DATASETS.values():
        sub = convert_datasets.add_parser(
            spec.name,
            help=f"Convert {spec.display_name} into the unified crop layout.",
            description=f"Convert {spec.display_name} into visual/, audio/, and split JSON files.",
        )
        spec.add_convert_args(sub)
        sub.set_defaults(_handler=spec.run_convert)

    split_parser = action_subparsers.add_parser(
        "split",
        help="Generate fold annotations from an existing dataset.json.",
        description=(
            "Create fold-specific crop-layout JSON files by assigning "
            "database entries to subset=training or subset=validation."
        ),
    )
    split_datasets = split_parser.add_subparsers(
        dest="dataset",
        required=True,
        metavar="DATASET",
    )
    for spec in DATASETS.values():
        sub = split_datasets.add_parser(
            spec.name,
            help=f"Generate fold annotations for {spec.display_name}.",
            description=f"Generate fold annotations for {spec.display_name}.",
        )
        spec.add_split_args(sub)
        sub.set_defaults(_handler=spec.run_split)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "_handler", None)
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args) or 0)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        raise SystemExit(f"error: {exc}")
