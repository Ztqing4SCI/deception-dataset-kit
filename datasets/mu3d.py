"""MU3D dataset conversion and fold generation."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from core.args import (
    add_common_conversion_args,
    add_common_split_args,
    validate_common_conversion_args,
)
from core.media.pipeline import convert_samples, print_conversion_summary
from core.schema import (
    FULL_ANNOTATION_NAME,
    VIDEO_EXTENSIONS,
    Sample,
    build_dataset_payload,
    load_base_payload,
    write_json,
)
from core.splits import annotate_stratified_random, write_split_outputs


MU3D_FILENAME_PATTERN = re.compile(
    r"^(?P<group>[A-Za-z]{2})(?P<number>\d+)_(?P<condition>[0-9A-Za-z]+)$"
)
# MU3D file names encode lie/truth in the trailing condition token:
# truth variants end with T and lie variants end with L.
MU3D_CONDITION_TO_LABEL = {
    "1PT": "Truthful",
    "2NL": "Deceptive",
    "3NT": "Truthful",
    "4PL": "Deceptive",
    "PT": "Truthful",
}


def normalize_mu3d_condition(condition: str, source_name: str) -> str:
    normalized = condition.strip().upper()
    if normalized == "PT":
        return "1PT"
    if normalized in {"1PT", "2NL", "3NT", "4PL"}:
        return normalized
    raise ValueError(
        f"Unknown MU3D condition {condition!r} for video {source_name!r}. "
        "Expected one of 1PT, 2NL, 3NT, or 4PL."
    )


def parse_mu3d_video_name(video_name: str) -> tuple[str, str, str]:
    stem = Path(video_name).stem
    match = MU3D_FILENAME_PATTERN.match(stem)
    if match is None:
        raise ValueError(
            f"Invalid MU3D video name {video_name!r}. Expected names like BF001_1PT.wmv."
        )
    subject_key = f"{match.group('group').upper()}{int(match.group('number')):03d}"
    condition = normalize_mu3d_condition(match.group("condition"), video_name)
    label = MU3D_CONDITION_TO_LABEL[condition]
    return subject_key, condition, label


def collect_mu3d_samples(dataset_root: Path) -> list[Sample]:
    videos_root = dataset_root / "Videos"
    if not videos_root.is_dir():
        raise FileNotFoundError(f"Missing MU3D video directory: {videos_root}")

    samples: list[Sample] = []
    seen_video_ids: set[str] = set()
    for video_path in sorted(videos_root.iterdir()):
        if not video_path.is_file() or video_path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        subject_key, condition, label = parse_mu3d_video_name(video_path.name)
        video_id = f"{subject_key}_{condition}"
        if video_id in seen_video_ids:
            raise ValueError(
                f"Duplicate MU3D canonical video id {video_id!r}. "
                f"Conflicting source file: {video_path.name}"
            )
        seen_video_ids.add(video_id)
        samples.append(
            Sample(
                label=label,
                video_id=video_id,
                video_path=video_path,
                audio_path=video_path,
            )
        )

    if not samples:
        raise RuntimeError(f"No videos found under: {videos_root}")
    return samples


def subject_ids_for_samples(samples: list[Sample]) -> dict[str, str]:
    subject_keys = sorted({sample.video_id.rsplit("_", 1)[0] for sample in samples})
    width = max(3, len(str(len(subject_keys))))
    subject_id_by_key = {
        subject_key: f"{index:0{width}d}"
        for index, subject_key in enumerate(subject_keys, start=1)
    }
    return {
        sample.video_id: subject_id_by_key[sample.video_id.rsplit("_", 1)[0]]
        for sample in samples
    }


def split_mu3d(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    seed: int = 42,
    num_folds: int = 5,
) -> dict[str, Any]:
    return annotate_stratified_random(payload, output_dir, "mu3d", seed, num_folds)


def add_convert_args(parser: argparse.ArgumentParser) -> None:
    add_common_conversion_args(parser, "MU3D")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for MU3D stratified random folds.",
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=5,
        help="Number of MU3D stratified random folds to generate.",
    )


def run_convert(args: argparse.Namespace) -> int:
    validate_common_conversion_args(args)
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    samples = collect_mu3d_samples(dataset_root)
    output_root.mkdir(parents=True, exist_ok=True)
    subject_ids = subject_ids_for_samples(samples)

    stats = convert_samples(samples=samples, output_root=output_root, args=args)
    payload = build_dataset_payload(samples, subject_ids=subject_ids)
    json_path = output_root / args.json_name

    if args.skip_splits:
        write_json(payload, json_path)
    else:
        write_split_outputs(
            base_payload=payload,
            output_dir=output_root,
            source_path=output_root / FULL_ANNOTATION_NAME,
            split_fn=lambda p, out: split_mu3d(
                p,
                out,
                seed=args.seed,
                num_folds=args.num_folds,
            ),
        )

    print_conversion_summary(
        item_label="videos",
        item_count=len(samples),
        stats=stats,
        args=args,
        output_root=output_root,
        json_path=json_path,
    )
    return 0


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
        split_fn=lambda p, out: split_mu3d(
            p,
            out,
            seed=args.seed,
            num_folds=args.num_folds,
        ),
    )
    return 0
