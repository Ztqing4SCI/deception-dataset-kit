"""DOLOS fold generation (official protocol CSV, subject-disjoint, and stratified)."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any

from core.args import add_common_split_args
from core.schema import load_base_payload, write_json
from core.splits import (
    annotate_stratified_group_random,
    annotate_stratified_random,
    make_fold_payload,
    subset_counts,
    write_split_outputs,
)


def find_dolos_folds(protocol_dir: Path) -> list[int]:
    folds: set[int] = set()
    # The official protocol uses ``train_foldN.csv``/``test_foldN.csv``;
    # published DOLOS split bundles also commonly use ``trainN.csv``/``testN.csv``.
    pattern = re.compile(r"^(train|test)(?:_fold)?(\d+)\.csv$")
    for item in protocol_dir.iterdir():
        match = pattern.match(item.name)
        if match:
            folds.add(int(match.group(2)))
    return sorted(folds)


def dolos_protocol_path(protocol_dir: Path, split: str, fold_number: int) -> Path:
    for filename in (f"{split}_fold{fold_number}.csv", f"{split}{fold_number}.csv"):
        path = protocol_dir / filename
        if path.exists():
            return path
    return protocol_dir / f"{split}_fold{fold_number}.csv"


def read_protocol_names(path: Path) -> list[str]:
    names: list[str] = []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        for row in reader:
            if row:
                names.append(Path(row[0].strip()).stem)
    return names


def compact_video_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def build_compact_crop_id_map(crop_ids: set[str]) -> dict[str, str]:
    crop_id_by_key: dict[str, str] = {}
    collisions: dict[str, list[str]] = {}
    for crop_id in sorted(crop_ids):
        key = compact_video_name(crop_id)
        existing = crop_id_by_key.get(key)
        if existing is not None:
            collisions.setdefault(key, [existing]).append(crop_id)
            continue
        crop_id_by_key[key] = crop_id

    if collisions:
        preview = "; ".join(
            f"{key}: {', '.join(values)}" for key, values in list(collisions.items())[:5]
        )
        suffix = "" if len(collisions) <= 5 else f"; ... and {len(collisions) - 5} more"
        raise ValueError(f"Ambiguous DOLOS crop video ids after normalization: {preview}{suffix}")
    return crop_id_by_key


def match_protocol_names(
    protocol_names: set[str],
    crop_id_by_key: dict[str, str],
) -> tuple[set[str], list[str]]:
    matched_ids: set[str] = set()
    missing_names: list[str] = []
    for protocol_name in sorted(protocol_names):
        crop_id = crop_id_by_key.get(compact_video_name(protocol_name))
        if crop_id is None:
            missing_names.append(protocol_name)
            continue
        matched_ids.add(crop_id)
    return matched_ids, missing_names


DEFAULT_PROTOCOL_DIR_NAME = "Training_Protocols"


def dolos_protocol_dir_candidates(
    dataset_root: Path | None,
    dataset_json: Path | None,
) -> list[Path]:
    """Return candidate default protocol directories in resolution order."""
    candidates: list[Path] = []
    if dataset_root is not None:
        candidates.append(dataset_root.expanduser().resolve() / DEFAULT_PROTOCOL_DIR_NAME)
        return candidates
    if dataset_json is not None:
        json_dir = dataset_json.expanduser().resolve().parent
        candidates.append(json_dir / DEFAULT_PROTOCOL_DIR_NAME)
        # Crop outputs commonly sit next to the source dataset, e.g.
        # Deception/DOLOS-crop/dataset.json -> Deception/DOLOS/Training_Protocols.
        if json_dir.name.lower().endswith("-crop"):
            source_dir_name = json_dir.name[: -len("-crop")]
            if source_dir_name:
                candidates.append(
                    json_dir.parent / source_dir_name / DEFAULT_PROTOCOL_DIR_NAME
                )
    unique_candidates: list[Path] = []
    for candidate in candidates:
        if candidate not in unique_candidates:
            unique_candidates.append(candidate)
    return unique_candidates


def resolve_dolos_protocol_dir(
    protocol_dir: Path | None,
    dataset_root: Path | None,
    dataset_json: Path | None,
) -> Path | None:
    """Resolve the DOLOS protocol directory from explicit args or defaults."""
    if protocol_dir is not None:
        return protocol_dir.expanduser().resolve()
    for candidate in dolos_protocol_dir_candidates(dataset_root, dataset_json):
        if candidate.is_dir():
            return candidate
    return None


def annotate_dolos_protocol(
    payload: dict[str, Any],
    output_dir: Path,
    protocol_dir: Path | None,
) -> dict[str, Any]:
    if protocol_dir is None:
        raise ValueError(
            "Could not resolve a DOLOS protocol directory for --split-strategy protocol. "
            "Pass --protocol-dir /path/to/DOLOS/Training_Protocols, pass --dataset-root "
            "/path/to/DOLOS (expects <dataset-root>/Training_Protocols), or place "
            "Training_Protocols/ next to --dataset-json."
        )
    if not protocol_dir.is_dir():
        raise FileNotFoundError(f"DOLOS protocol directory not found: {protocol_dir}")

    fold_numbers = find_dolos_folds(protocol_dir)
    if not fold_numbers:
        raise FileNotFoundError(
            f"No DOLOS train/test fold CSV files found in: {protocol_dir} "
            "(expected train_foldN.csv/test_foldN.csv or trainN.csv/testN.csv)."
        )

    crop_ids = set(payload["database"].keys())
    crop_id_by_key = build_compact_crop_id_map(crop_ids)
    report: dict[str, Any] = {
        "dataset": "dolos",
        "split_method": "protocol_csv",
        "protocol_dir": str(protocol_dir),
        "folds": {},
        "protocol_missing_in_crop": [],
        "crop_not_in_protocol": [],
    }
    protocol_key_union: set[str] = set()
    protocol_missing_in_crop: set[str] = set()

    for fold_number in fold_numbers:
        train_csv = dolos_protocol_path(protocol_dir, "train", fold_number)
        test_csv = dolos_protocol_path(protocol_dir, "test", fold_number)
        if not train_csv.exists() or not test_csv.exists():
            raise FileNotFoundError(
                f"Missing protocol files for fold {fold_number}: {train_csv.name}, {test_csv.name}"
            )

        protocol_train = set(read_protocol_names(train_csv))
        protocol_test = set(read_protocol_names(test_csv))
        protocol_key_union.update(compact_video_name(name) for name in protocol_train)
        protocol_key_union.update(compact_video_name(name) for name in protocol_test)
        protocol_train_ids, missing_train = match_protocol_names(protocol_train, crop_id_by_key)
        protocol_test_ids, missing_test = match_protocol_names(protocol_test, crop_id_by_key)
        protocol_missing_in_crop.update(missing_train)
        protocol_missing_in_crop.update(missing_test)

        validation_ids = protocol_test_ids
        training_ids = protocol_train_ids - validation_ids
        overlapping_ids = sorted(protocol_train_ids & protocol_test_ids)
        included_ids = training_ids | validation_ids
        excluded_crop_ids = crop_ids - included_ids

        fold_payload = make_fold_payload(payload, training_ids, validation_ids)
        output_path = output_dir / f"dataset_fold{fold_number}.json"
        write_json(fold_payload, output_path)

        report["folds"][f"fold{fold_number}"] = {
            "training": subset_counts(fold_payload).get("training", 0),
            "validation": subset_counts(fold_payload).get("validation", 0),
            "included": len(included_ids),
            "protocol_train": len(protocol_train),
            "protocol_test": len(protocol_test),
            "protocol_train_matched": len(protocol_train_ids),
            "protocol_test_matched": len(protocol_test_ids),
            "overlap_validation_preferred": overlapping_ids,
            "crop_excluded_from_this_fold": sorted(excluded_crop_ids),
        }
        print(
            f"Wrote {output_path}: "
            f"training={report['folds'][f'fold{fold_number}']['training']} "
            f"validation={report['folds'][f'fold{fold_number}']['validation']} "
            f"included={len(included_ids)}"
        )

    report["protocol_missing_in_crop"] = sorted(protocol_missing_in_crop)
    report["crop_not_in_protocol"] = sorted(
        crop_id for crop_id in crop_ids if compact_video_name(crop_id) not in protocol_key_union
    )
    return report


def split_dolos(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    strategy: str = "protocol",
    seed: int = 42,
    num_folds: int | None = None,
    protocol_dir: Path | None = None,
) -> dict[str, Any]:
    if strategy == "protocol":
        return annotate_dolos_protocol(payload, output_dir, protocol_dir)
    resolved_folds = num_folds if num_folds is not None else 3
    if strategy == "subject":
        return annotate_stratified_group_random(
            payload,
            output_dir,
            "dolos",
            seed,
            resolved_folds,
            group_field="subject_id",
            report_extra={"split_method": "stratified_group_by_subject"},
        )
    if strategy == "stratified":
        return annotate_stratified_random(
            payload,
            output_dir,
            "dolos",
            seed,
            resolved_folds,
            report_extra={"split_method": "stratified_random"},
        )
    raise ValueError(f"Unsupported DOLOS split strategy: {strategy}")


def add_split_args(parser: argparse.ArgumentParser) -> None:
    add_common_split_args(parser)
    parser.add_argument(
        "--split-strategy",
        choices=("protocol", "stratified", "subject"),
        default="protocol",
        help="Fold strategy: official protocol CSVs (default), stratified random, or subject-disjoint.",
    )
    parser.add_argument(
        "--protocol-dir",
        type=Path,
        default=None,
        help=(
            "DOLOS split directory containing train_foldN.csv/test_foldN.csv or "
            "trainN.csv/testN.csv. Optional: defaults to <dataset-root>/Training_Protocols "
            "when --dataset-root is given, otherwise Training_Protocols/ next to "
            "--dataset-json (or in the sibling source directory of a *-crop dataset JSON)."
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help=(
            "Optional DOLOS source dataset root. Used to locate the default protocol "
            "directory <dataset-root>/Training_Protocols when --protocol-dir is omitted."
        ),
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=None,
        help="Number of folds for stratified or subject strategies (default: 3).",
    )


def run_split(args: argparse.Namespace) -> int:
    dataset_json = args.dataset_json.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    protocol_dir = resolve_dolos_protocol_dir(
        protocol_dir=args.protocol_dir,
        dataset_root=args.dataset_root,
        dataset_json=dataset_json,
    )

    base_payload = load_base_payload(dataset_json, output_dir)
    write_split_outputs(
        base_payload=base_payload,
        output_dir=output_dir,
        source_path=dataset_json,
        split_fn=lambda p, out: split_dolos(
            p,
            out,
            strategy=args.split_strategy,
            seed=args.seed,
            num_folds=args.num_folds,
            protocol_dir=protocol_dir,
        ),
    )
    return 0
