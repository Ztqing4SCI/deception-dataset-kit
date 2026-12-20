"""Box of Lies fold generation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from core.args import add_common_split_args
from core.schema import load_base_payload
from core.splits import annotate_stratified_random, write_split_outputs


def split_boxoflies(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    seed: int = 42,
    num_folds: int = 5,
) -> dict[str, Any]:
    return annotate_stratified_random(payload, output_dir, "boxoflies", seed, num_folds)


def add_split_args(parser: argparse.ArgumentParser) -> None:
    add_common_split_args(parser)
    parser.add_argument(
        "--num-folds",
        type=int,
        default=5,
        help="Number of stratified random folds to generate (default: 5).",
    )


def run_split(args: argparse.Namespace) -> int:
    dataset_json = args.dataset_json.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    base_payload = load_base_payload(dataset_json, output_dir)
    write_split_outputs(
        base_payload=base_payload,
        output_dir=output_dir,
        source_path=dataset_json,
        split_fn=lambda p, out: split_boxoflies(
            p,
            out,
            seed=args.seed,
            num_folds=args.num_folds,
        ),
    )
    return 0
