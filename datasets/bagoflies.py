"""Bag-of-Lies dataset conversion and fold generation."""

from __future__ import annotations

import argparse
import csv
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
    Sample,
    build_dataset_payload,
    load_base_payload,
    write_json,
)
from core.splits import (
    annotate_stratified_group_random,
    annotate_stratified_random,
    label_count_for_ids,
    make_fold_payload,
    subject_ids_for_payload,
    subset_counts,
    validate_num_folds,
    write_split_outputs,
)


TRUTH_TO_LABEL = {"1": "Truthful", "0": "Deceptive"}
REQUIRED_COLUMNS = ("run", "truth", "usernum", "video")
RESTRICTED_BAGOFLIES_SUBJECT = "User_12"


def normalize_subject_id(value: str) -> str:
    text = str(value).strip()
    digits = text[5:] if text.lower().startswith("user_") else text
    if not digits.isdigit():
        raise ValueError(f"Invalid Bag-of-Lies subject: {value!r}")
    return f"User_{int(digits)}"


def subject_natural_key(value: str) -> tuple[int, str]:
    match = re.fullmatch(r"User_(\d+)", str(value))
    if match:
        return (0, f"{int(match.group(1)):09d}")
    return (1, str(value))


def read_annotations(annotations_path: Path) -> list[dict[str, str]]:
    with annotations_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        missing = [column for column in REQUIRED_COLUMNS if column not in headers]
        if missing:
            raise ValueError(
                f"{annotations_path} is missing required columns: {', '.join(missing)}"
            )
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"No samples found in: {annotations_path}")
    return rows


def collect_bagoflies_samples(
    dataset_root: Path,
) -> tuple[list[Sample], dict[str, str]]:
    annotations_path = dataset_root / "Annotations.csv"
    if not annotations_path.is_file():
        raise FileNotFoundError(f"Bag-of-Lies annotations not found: {annotations_path}")

    samples: list[Sample] = []
    subject_ids: dict[str, str] = {}
    seen_ids: set[str] = set()
    missing_videos: list[Path] = []
    for row in read_annotations(annotations_path):
        truth = str(row["truth"]).strip()
        if truth not in TRUTH_TO_LABEL:
            raise ValueError(f"Unexpected Bag-of-Lies truth value: {truth!r}")
        usernum = str(row["usernum"]).strip()
        run = str(row["run"]).strip()
        subject_id = normalize_subject_id(usernum)
        video_id = f"{subject_id}_run_{int(run)}"
        if video_id in seen_ids:
            raise ValueError(f"Duplicate Bag-of-Lies video id: {video_id}")
        seen_ids.add(video_id)
        video_path = (dataset_root / str(row["video"])).resolve()
        if not video_path.is_file():
            missing_videos.append(video_path)
        samples.append(
            Sample(
                label=TRUTH_TO_LABEL[truth],
                video_id=video_id,
                video_path=video_path,
                audio_path=video_path,
            )
        )
        subject_ids[video_id] = subject_id

    if missing_videos:
        preview = "\n".join(str(path) for path in missing_videos[:10])
        suffix = "" if len(missing_videos) <= 10 else f"\n... and {len(missing_videos) - 10} more"
        raise FileNotFoundError(f"Missing Bag-of-Lies video files:\n{preview}{suffix}")
    return samples, subject_ids


def parse_subject_exclusions(exclude_subjects: list[str] | None) -> set[str]:
    requested: set[str] = set()
    for value in exclude_subjects or []:
        for part in str(value).split(","):
            if part.strip():
                requested.add(normalize_subject_id(part))
    return requested


def resolve_subject_exclusions(
    known_subjects: set[str],
    exclude_subjects: list[str] | None,
    include_user12: bool = False,
) -> list[str]:
    """Combine the default User_12 license exclusion with explicit exclusions.

    User_12 is excluded by default. ``include_user12=True`` removes only that
    implicit default; explicit ``--exclude-subject`` values always win, so
    including User_12 while also excluding 12/User_12 still excludes it.
    """
    explicit = parse_subject_exclusions(exclude_subjects)
    unknown = sorted(explicit - known_subjects)
    if unknown:
        raise ValueError(
            "--exclude-subject not found in Annotations.csv: " + ", ".join(unknown)
        )
    requested = set(explicit)
    if not include_user12 and RESTRICTED_BAGOFLIES_SUBJECT in known_subjects:
        requested.add(RESTRICTED_BAGOFLIES_SUBJECT)
    return sorted(requested, key=subject_natural_key)


def apply_subject_exclusions(
    samples: list[Sample],
    subject_ids: dict[str, str],
    exclude_subjects: list[str] | None,
) -> tuple[list[Sample], dict[str, str]]:
    requested = parse_subject_exclusions(exclude_subjects)
    if not requested:
        return samples, subject_ids

    known = set(subject_ids.values())
    unknown = sorted(requested - known)
    if unknown:
        raise ValueError(
            "--exclude-subject not found in Annotations.csv: " + ", ".join(unknown)
        )
    kept_samples = [sample for sample in samples if subject_ids[sample.video_id] not in requested]
    if not kept_samples:
        raise RuntimeError(
            "All Bag-of-Lies samples were excluded. User_12 is excluded by default under the "
            "official license unless --include-user12 is passed."
        )
    kept_ids = {
        video_id: subject_id
        for video_id, subject_id in subject_ids.items()
        if subject_id not in requested
    }
    return kept_samples, kept_ids


def annotate_bagoflies_protocol(
    payload: dict[str, Any],
    output_dir: Path,
    seed: int,
    num_folds: int = 3,
) -> dict[str, Any]:
    """Official Set B protocol: subject-disjoint folds of 12/12/11 users.

    The Bag-of-Lies paper only publishes the fold sizes, not the member list;
    the subject-to-fold assignment is reproduced as a seeded KFold shuffle.
    """
    from sklearn.model_selection import KFold

    validate_num_folds(num_folds)
    subject_by_video = subject_ids_for_payload(payload)
    subjects = sorted(set(subject_by_video.values()), key=subject_natural_key)
    if len(subjects) < num_folds:
        raise ValueError(
            f"--num-folds={num_folds} requires at least {num_folds} unique subject_id values, "
            f"but only found {len(subjects)}."
        )
    video_ids = list(payload["database"].keys())
    splitter = KFold(n_splits=num_folds, shuffle=True, random_state=seed)
    report: dict[str, Any] = {
        "dataset": "bagoflies",
        "seed": seed,
        "num_folds": num_folds,
        "group_field": "subject_id",
        "split_method": "official_protocol_subject_folds",
        "folds": {},
    }
    for fold_index, (train_subject_indices, validation_subject_indices) in enumerate(
        splitter.split(subjects),
        start=1,
    ):
        training_subjects = {subjects[index] for index in train_subject_indices}
        validation_subjects = {subjects[index] for index in validation_subject_indices}
        training_ids = {
            video_id
            for video_id in video_ids
            if subject_by_video[video_id] in training_subjects
        }
        validation_ids = {
            video_id
            for video_id in video_ids
            if subject_by_video[video_id] in validation_subjects
        }
        fold_payload = make_fold_payload(payload, training_ids, validation_ids)
        output_path = output_dir / f"dataset_fold{fold_index}.json"
        write_json(fold_payload, output_path)
        report["folds"][f"fold{fold_index}"] = {
            "training": subset_counts(fold_payload).get("training", 0),
            "validation": subset_counts(fold_payload).get("validation", 0),
            "training_groups": len(training_subjects),
            "validation_groups": len(validation_subjects),
            "validation_label_counts": label_count_for_ids(payload, validation_ids),
            "validation_subjects": sorted(validation_subjects, key=subject_natural_key),
        }
        print(
            f"Wrote {output_path}: "
            f"training={report['folds'][f'fold{fold_index}']['training']} "
            f"validation={report['folds'][f'fold{fold_index}']['validation']} "
            f"validation_groups={len(validation_subjects)}"
        )
    return report


def split_bagoflies(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    strategy: str = "protocol",
    seed: int = 42,
    num_folds: int | None = None,
) -> dict[str, Any]:
    resolved_folds = num_folds if num_folds is not None else (3 if strategy == "protocol" else 5)
    if strategy == "protocol":
        return annotate_bagoflies_protocol(payload, output_dir, seed, resolved_folds)
    if strategy == "subject":
        return annotate_stratified_group_random(
            payload,
            output_dir,
            "bagoflies",
            seed,
            resolved_folds,
            group_field="subject_id",
            report_extra={"split_method": "stratified_group_by_subject"},
        )
    if strategy == "stratified":
        return annotate_stratified_random(payload, output_dir, "bagoflies", seed, resolved_folds)
    raise ValueError(f"Unsupported Bag-of-Lies split strategy: {strategy}")


def add_convert_args(parser: argparse.ArgumentParser) -> None:
    add_common_conversion_args(parser, "Bag-of-Lies")
    parser.add_argument(
        "--split-strategy",
        choices=("protocol", "subject", "stratified"),
        default="protocol",
        help=(
            "Fold strategy: official Set B subject protocol (3 folds of 12/12/11 subjects), "
            "subject-disjoint StratifiedGroupKFold, or label-stratified random folds."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for randomized folds.",
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=None,
        help="Number of folds to generate. Defaults to 3 for protocol and 5 otherwise.",
    )
    parser.add_argument(
        "--exclude-subject",
        action="append",
        default=None,
        metavar="SUBJECT",
        help=(
            "Additional subject to exclude from the converted dataset; accepts usernum (12) "
            "or subject id (User_12). Repeatable or comma-separated. Explicit exclusions "
            "always win, even with --include-user12. User_12 is excluded by default because "
            "the official Bag-of-Lies license forbids using User_12 in any publication or "
            "derived work."
        ),
    )
    parser.add_argument(
        "--include-user12",
        dest="include_user12",
        action="store_true",
        help=(
            "Explicitly re-include subject User_12, who is excluded by default under the "
            "official Bag-of-Lies license (which forbids using User_12 in any publication or "
            "derived work). Use only to reproduce legacy reference outputs or for specially "
            "approved research; the caller is responsible for license compliance. Explicit "
            "--exclude-subject values still win: --include-user12 with --exclude-subject 12 "
            "keeps User_12 excluded."
        ),
    )


def run_convert(args: argparse.Namespace) -> int:
    validate_common_conversion_args(args)
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    samples, subject_ids = collect_bagoflies_samples(dataset_root)
    excluded_subjects = resolve_subject_exclusions(
        set(subject_ids.values()),
        args.exclude_subject,
        include_user12=bool(getattr(args, "include_user12", False)),
    )
    samples, subject_ids = apply_subject_exclusions(samples, subject_ids, excluded_subjects)
    output_root.mkdir(parents=True, exist_ok=True)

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
            split_fn=lambda p, out: split_bagoflies(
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
        choices=("protocol", "subject", "stratified"),
        default="protocol",
        help=(
            "Fold strategy: official Set B subject protocol (default), "
            "subject-disjoint StratifiedGroupKFold, or label-stratified random folds."
        ),
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=None,
        help="Number of folds to generate. Defaults to 3 for protocol and 5 otherwise.",
    )


def run_split(args: argparse.Namespace) -> int:
    dataset_json = args.dataset_json.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    base_payload = load_base_payload(dataset_json, output_dir)
    write_split_outputs(
        base_payload=base_payload,
        output_dir=output_dir,
        source_path=dataset_json,
        split_fn=lambda p, out: split_bagoflies(
            p,
            out,
            strategy=args.split_strategy,
            seed=args.seed,
            num_folds=args.num_folds,
        ),
    )
    return 0
