"""Real-life Trial dataset conversion and fold generation."""

from __future__ import annotations

import argparse
import json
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
    Sample,
    build_dataset_payload,
    collect_labeled_clips,
    load_base_payload,
    write_json,
)
from core.splits import (
    annotate_stratified_group_random,
    annotate_stratified_random,
    write_split_outputs,
)


IDENTITY_MAP_PATH = Path(__file__).with_name("identity.json")


def load_identity_map(identity_map_path: Path = IDENTITY_MAP_PATH) -> dict[str, str]:
    payload = json.loads(identity_map_path.read_text(encoding="utf-8"))
    videos = payload.get("videos")
    if not isinstance(videos, dict) or not videos:
        raise ValueError(f"{identity_map_path} must contain a non-empty videos mapping.")
    return {str(video_id): str(subject_id) for video_id, subject_id in videos.items()}


def subject_ids_for_samples(samples: list[Sample]) -> dict[str, str]:
    if not IDENTITY_MAP_PATH.is_file():
        raise FileNotFoundError(f"Real-life Trial identity map not found: {IDENTITY_MAP_PATH}")

    identity_by_video = load_identity_map(IDENTITY_MAP_PATH)
    sample_ids = {sample.video_id for sample in samples}
    missing_ids = sorted(sample_ids - set(identity_by_video))
    if missing_ids:
        preview = ", ".join(missing_ids[:10])
        suffix = "" if len(missing_ids) <= 10 else f", ... and {len(missing_ids) - 10} more"
        raise ValueError(
            f"Real-life Trial identity map is missing converted video ids: {preview}{suffix}"
        )
    return {sample.video_id: identity_by_video[sample.video_id] for sample in samples}


def split_reallife(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    strategy: str = "stratified",
    seed: int = 42,
    num_folds: int = 5,
) -> dict[str, Any]:
    if strategy == "subject":
        return annotate_stratified_group_random(
            payload,
            output_dir,
            "reallife",
            seed,
            num_folds,
            group_field="subject_id",
            report_extra={"split_method": "stratified_group_by_subject"},
        )
    if strategy == "stratified":
        return annotate_stratified_random(payload, output_dir, "reallife", seed, num_folds)
    raise ValueError(f"Unsupported Real-life Trial split strategy: {strategy}")


def add_convert_args(parser: argparse.ArgumentParser) -> None:
    add_common_conversion_args(parser, "Real-life Trial")
    parser.add_argument(
        "--split-strategy",
        choices=("stratified", "subject"),
        default="stratified",
        help="Fold strategy: label-stratified random folds or subject-disjoint folds.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for Real-life Trial folds.",
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=5,
        help="Number of Real-life Trial folds to generate.",
    )


def run_convert(args: argparse.Namespace) -> int:
    validate_common_conversion_args(args)
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    samples = collect_labeled_clips(dataset_root, "Real-life Trial")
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
            split_fn=lambda p, out: split_reallife(
                p,
                out,
                strategy=args.split_strategy,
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
        split_strategy=args.split_strategy,
    )
    return 0


def add_split_args(parser: argparse.ArgumentParser) -> None:
    add_common_split_args(parser)
    parser.add_argument(
        "--split-strategy",
        choices=("stratified", "subject"),
        default="stratified",
        help="Fold strategy: label-stratified random folds or subject-disjoint folds.",
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=5,
        help="Number of folds to generate (default: 5).",
    )


def run_split(args: argparse.Namespace) -> int:
    dataset_json = args.dataset_json.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    base_payload = load_base_payload(dataset_json, output_dir)
    write_split_outputs(
        base_payload=base_payload,
        output_dir=output_dir,
        source_path=dataset_json,
        split_fn=lambda p, out: split_reallife(
            p,
            out,
            strategy=args.split_strategy,
            seed=args.seed,
            num_folds=args.num_folds,
        ),
    )
    return 0
