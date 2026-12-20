"""Common CLI argument builders and validators shared across commands."""

from __future__ import annotations

import argparse
from pathlib import Path


def add_common_conversion_args(parser: argparse.ArgumentParser, dataset_name: str) -> None:
    parser.add_argument(
        "--dataset-root",
        required=True,
        type=Path,
        help=f"Path to the {dataset_name} source dataset root.",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Directory where visual/, audio/, and JSON annotation files will be written.",
    )
    parser.add_argument(
        "--json-name",
        default="dataset.json",
        help="Name of the generated annotation JSON when --skip-splits is used.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing visual frame folders, face folders, waveform WAV files, and spectrogram PNG files.",
    )
    parser.add_argument(
        "--extract-faces",
        action="store_true",
        help="Also extract MTCNN-aligned 224x224 face crops into visual/faces/<video_id>/.",
    )
    parser.add_argument(
        "--extract-spectrograms",
        action="store_true",
        help="Also convert extracted waveform WAV files into audio/spectrograms/<video_id>.png.",
    )
    parser.add_argument(
        "--skip-splits",
        action="store_true",
        help="Only generate the annotation JSON; do not write dataset_foldN.json files.",
    )


def validate_common_conversion_args(args: argparse.Namespace) -> None:
    json_name = Path(args.json_name)
    if json_name.name != args.json_name:
        raise ValueError("--json-name must be a file name, not a path.")


def add_common_split_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset-json",
        required=True,
        type=Path,
        help="Path to the source annotation JSON.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where fold JSON files and split_report.json will be written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for randomized fold assignment.",
    )
