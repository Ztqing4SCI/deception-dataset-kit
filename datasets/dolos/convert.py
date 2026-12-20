"""DOLOS dataset conversion into the project crop layout."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from core.args import add_common_conversion_args, validate_common_conversion_args
from core.xlsx import compact_column_name, find_column, normalize_text, read_xlsx_rows
from core.media.pipeline import convert_samples, print_conversion_summary
from core.schema import (
    FULL_ANNOTATION_NAME,
    VIDEO_EXTENSIONS,
    Sample,
    build_dataset_payload,
    resolve_case_insensitive,
    unique_video_id,
    write_json,
)
from core.splits import write_split_outputs
from datasets.dolos.split import split_dolos


DEFAULT_METADATA_XLSX_NAME = "Dolos.xlsx"
FILE_COLUMN_ALIASES = (
    "file_name",
    "file name",
    "file name of the video clip",
    "filename",
    "file",
    "clip_name",
    "clip name",
    "clip filename",
    "clip file",
    "clip",
    "video_name",
    "video name",
    "video filename",
    "video file",
    "video",
)
PARTICIPANT_COLUMN_ALIASES = (
    "Participants name",
    "Participant name",
    "Participants",
    "Participant",
    "subject_name",
    "subject name",
    "subject",
)
LABEL_COLUMN_ALIASES = (
    'Label "truth" or "deception"',
    "label truth or deception",
    "label",
    "class",
    "truth or deception",
)


def read_dolos_metadata(path: Path) -> tuple[list[dict[str, str]], str, str, str]:
    rows = read_xlsx_rows(path)
    for header_index, row in enumerate(rows):
        headers = [normalize_text(value) for value in row]
        file_column = find_column(headers, FILE_COLUMN_ALIASES)
        label_column = find_column(headers, LABEL_COLUMN_ALIASES)
        participant_column = find_column(headers, PARTICIPANT_COLUMN_ALIASES)
        if file_column is None or label_column is None or participant_column is None:
            continue

        records: list[dict[str, str]] = []
        for data_row in rows[header_index + 1 :]:
            if not any(data_row):
                continue
            record = {
                header: normalize_text(data_row[index]) if index < len(data_row) else ""
                for index, header in enumerate(headers)
                if header
            }
            records.append(record)
        return records, file_column, label_column, participant_column

    raise ValueError(
        f"Could not find DOLOS metadata columns in {path}. "
        'Expected file name, label "truth" or "deception", and participant name columns.'
    )


def normalize_video_key(value: object) -> str:
    text = normalize_text(value).replace("\\", "/")
    if not text:
        return ""
    return Path(text).stem


def compact_video_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", normalize_video_key(value).lower())


def strip_generated_row_suffix(video_key: str) -> str:
    return re.sub(r"__row\d+$", "", video_key)


def normalize_dolos_label(value: object, video_key: str) -> str:
    label_key = compact_column_name(normalize_text(value))
    if label_key in {"truth", "true", "truthful"}:
        return "Truthful"
    if label_key in {"deception", "deceptive", "lie", "lying"}:
        return "Deceptive"
    raise ValueError(f"Unknown DOLOS label {value!r} for video {video_key!r}.")


def metadata_by_video(path: Path) -> tuple[dict[str, dict[str, str]], str, str, str]:
    records, file_column, label_column, participant_column = read_dolos_metadata(path)
    metadata: dict[str, dict[str, str]] = {}
    for record in records:
        video_key = normalize_video_key(record.get(file_column, ""))
        if not video_key:
            continue
        participant_name = normalize_text(record.get(participant_column, ""))
        if not participant_name:
            raise ValueError(f"DOLOS metadata is missing participant name for video {video_key!r}.")
        item = {
            "label": normalize_dolos_label(record.get(label_column, ""), video_key),
            "subject_key": participant_name,
        }
        existing = metadata.get(video_key)
        if existing is not None and existing != item:
            raise ValueError(f"DOLOS metadata has conflicting rows for video {video_key!r}.")
        metadata[video_key] = item

    if not metadata:
        raise ValueError(f"No video rows were found in DOLOS metadata: {path}")
    return metadata, file_column, label_column, participant_column


def metadata_match_for_video(
    metadata: dict[str, dict[str, str]],
    video_key: str,
) -> tuple[str, dict[str, str]] | None:
    normalized_key = normalize_video_key(video_key)
    candidate_keys = [normalized_key, strip_generated_row_suffix(normalized_key)]
    for candidate_key in candidate_keys:
        if candidate_key in metadata:
            return candidate_key, metadata[candidate_key]

    compact_keys = {compact_video_key(candidate_key) for candidate_key in candidate_keys}
    matches = [
        (key, item) for key, item in metadata.items() if compact_video_key(key) in compact_keys
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"DOLOS metadata has ambiguous matches for video {video_key!r}.")
    return None


def metadata_record_for_video(
    metadata: dict[str, dict[str, str]],
    video_key: str,
) -> dict[str, str] | None:
    match = metadata_match_for_video(metadata, video_key)
    return match[1] if match is not None else None


def collect_dolos_samples(dataset_root: Path, metadata_xlsx: Path) -> list[Sample]:
    clips_root = dataset_root / "Clips"
    if not clips_root.is_dir():
        raise FileNotFoundError(f"Missing DOLOS clip directory: {clips_root}")

    metadata, _, _, _ = metadata_by_video(metadata_xlsx)
    samples: list[Sample] = []
    used_ids: set[str] = set()
    seen_canonical_ids: set[str] = set()
    missing_metadata: list[str] = []
    duplicate_clips: list[str] = []

    video_paths = [
        item
        for item in sorted(clips_root.iterdir())
        if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS
    ]
    for video_path in video_paths:
        metadata_match = metadata_match_for_video(metadata, video_path.stem)
        if metadata_match is None:
            missing_metadata.append(video_path.stem)
            continue
        canonical_video_id, metadata_record = metadata_match
        if canonical_video_id in seen_canonical_ids:
            duplicate_clips.append(f"{video_path.name} -> {canonical_video_id}")
            continue
        seen_canonical_ids.add(canonical_video_id)
        label = metadata_record["label"]
        samples.append(
            Sample(
                label=label,
                video_id=unique_video_id(canonical_video_id, label, used_ids),
                video_path=video_path,
                audio_path=video_path,
            )
        )

    if not video_paths:
        raise RuntimeError(f"No videos found under: {clips_root}")
    if missing_metadata:
        preview = ", ".join(missing_metadata[:10])
        suffix = (
            ""
            if len(missing_metadata) <= 10
            else f", ... and {len(missing_metadata) - 10} more"
        )
        raise ValueError(f"DOLOS metadata is missing converted clip ids: {preview}{suffix}")
    if not samples:
        raise RuntimeError(f"No usable DOLOS clips found under: {clips_root}")
    if duplicate_clips:
        preview = ", ".join(duplicate_clips[:10])
        suffix = (
            ""
            if len(duplicate_clips) <= 10
            else f", ... and {len(duplicate_clips) - 10} more"
        )
        print(f"Skipped duplicate DOLOS clip files sharing metadata ids: {preview}{suffix}")
    return samples


def build_identity_payload(samples: list[Sample], metadata_xlsx: Path) -> dict[str, object]:
    if not metadata_xlsx.is_file():
        raise FileNotFoundError(f"DOLOS metadata spreadsheet not found: {metadata_xlsx}")

    metadata, file_column, label_column, subject_source = metadata_by_video(metadata_xlsx)
    subject_keys_by_sample: dict[str, str] = {}
    missing: list[str] = []
    for sample in samples:
        metadata_record = metadata_record_for_video(metadata, sample.video_path.stem)
        if metadata_record is None:
            missing.append(sample.video_id)
            continue
        subject_keys_by_sample[sample.video_id] = metadata_record["subject_key"]

    if missing:
        preview = ", ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f", ... and {len(missing) - 10} more"
        raise ValueError(f"DOLOS metadata is missing converted video ids: {preview}{suffix}")

    unique_subjects = sorted(set(subject_keys_by_sample.values()))
    width = max(3, len(str(len(unique_subjects))))
    subject_id_by_key = {
        subject_key: f"{index:0{width}d}"
        for index, subject_key in enumerate(unique_subjects, start=1)
    }

    return {
        "source": metadata_xlsx.name,
        "video_column": file_column,
        "label_column": label_column,
        "subject_source": subject_source,
        "videos": {
            sample.video_id: subject_id_by_key[subject_keys_by_sample[sample.video_id]]
            for sample in samples
        },
    }


def subject_ids_for_samples(samples: list[Sample], metadata_xlsx: Path) -> dict[str, str]:
    payload = build_identity_payload(samples, metadata_xlsx)
    return {str(video_id): str(subject_id) for video_id, subject_id in payload["videos"].items()}


def add_convert_args(parser: argparse.ArgumentParser) -> None:
    add_common_conversion_args(parser, "DOLOS")
    parser.add_argument(
        "--split-strategy",
        choices=("protocol", "stratified", "subject"),
        default="protocol",
        help="Fold strategy: official protocol, stratified random, or subject-disjoint.",
    )
    parser.add_argument(
        "--protocol-dir",
        type=Path,
        default=None,
        help="DOLOS Training_Protocols directory. Defaults to <dataset-root>/Training_Protocols.",
    )
    parser.add_argument(
        "--metadata-xlsx",
        type=Path,
        default=None,
        help="DOLOS metadata spreadsheet. Defaults to <dataset-root>/Dolos.xlsx.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used by stratified and subject-disjoint folds.",
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=None,
        help="Number of folds for stratified or subject strategies; defaults to 3.",
    )


def run_convert(args: argparse.Namespace) -> int:
    validate_common_conversion_args(args)
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    protocol_dir = (
        args.protocol_dir.expanduser().resolve()
        if args.protocol_dir
        else dataset_root / "Training_Protocols"
    )
    metadata_xlsx = (
        args.metadata_xlsx.expanduser().resolve()
        if args.metadata_xlsx
        else resolve_case_insensitive(dataset_root / DEFAULT_METADATA_XLSX_NAME)
    )

    samples = collect_dolos_samples(dataset_root, metadata_xlsx)
    output_root.mkdir(parents=True, exist_ok=True)
    subject_ids = subject_ids_for_samples(samples, metadata_xlsx)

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
            split_fn=lambda p, out: split_dolos(
                p,
                out,
                strategy=args.split_strategy,
                seed=args.seed,
                num_folds=args.num_folds,
                protocol_dir=protocol_dir,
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
