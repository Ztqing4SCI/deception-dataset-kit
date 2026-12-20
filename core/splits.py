"""Dataset-agnostic fold generation primitives and split report writer."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from core.schema import (
    FULL_ANNOTATION_NAME,
    REPORT_NAME,
    make_full_validation_payload,
    validate_annotation_payload,
    write_json,
)


def subset_counts(payload: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in payload["database"].values():
        subset = item.get("subset", "")
        counts[subset] = counts.get(subset, 0) + 1
    return counts


def label_count_for_ids(payload: dict[str, Any], ids: set[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for video_id in sorted(ids):
        label = payload["database"][video_id]["annotations"]["label"]
        counts[label] = counts.get(label, 0) + 1
    return counts


def validate_num_folds(num_folds: int) -> None:
    if num_folds < 2:
        raise ValueError("--num-folds must be at least 2.")


def make_fold_payload(
    base_payload: dict[str, Any],
    training_ids: set[str],
    validation_ids: set[str],
) -> dict[str, Any]:
    payload = {
        "labels": deepcopy(base_payload["labels"]),
        "database": {},
    }
    for video_id, item in base_payload["database"].items():
        if video_id in validation_ids:
            new_item = deepcopy(item)
            new_item["subset"] = "validation"
            payload["database"][video_id] = new_item
        elif video_id in training_ids:
            new_item = deepcopy(item)
            new_item["subset"] = "training"
            payload["database"][video_id] = new_item
    return payload


def subject_ids_for_payload(
    payload: dict[str, Any],
    field_name: str = "subject_id",
) -> dict[str, str]:
    subject_ids: dict[str, str] = {}
    missing_video_ids: list[str] = []

    for video_id, item in payload["database"].items():
        annotations = item.get("annotations", {})
        subject_id = annotations.get(field_name)
        if subject_id is None or str(subject_id).strip() == "":
            missing_video_ids.append(video_id)
            continue
        subject_ids[video_id] = str(subject_id)

    if missing_video_ids:
        preview = ", ".join(missing_video_ids[:10])
        suffix = (
            ""
            if len(missing_video_ids) <= 10
            else f", ... and {len(missing_video_ids) - 10} more"
        )
        raise ValueError(f"Missing annotations.{field_name} for video ids: {preview}{suffix}")
    return subject_ids


def write_split_outputs(
    *,
    base_payload: dict[str, Any],
    output_dir: Path,
    split_fn: Callable[[dict[str, Any], Path], dict[str, Any]],
    source_path: Path | None = None,
) -> dict[str, Any]:
    """Validate payload, write dataset.json, run dataset split_fn, and write split_report.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    validate_annotation_payload(base_payload, source_path or (output_dir / FULL_ANNOTATION_NAME))

    full_annotation_path = output_dir / FULL_ANNOTATION_NAME
    write_json(make_full_validation_payload(base_payload), full_annotation_path)
    print(f"Wrote full validation annotation: {full_annotation_path}")

    report = split_fn(base_payload, output_dir)

    report_path = output_dir / REPORT_NAME
    write_json(report, report_path)
    print(f"Wrote report: {report_path}")
    return report


def annotate_stratified_random(
    payload: dict[str, Any],
    output_dir: Path,
    dataset: str,
    seed: int,
    num_folds: int,
    report_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from sklearn.model_selection import StratifiedKFold

    validate_num_folds(num_folds)
    video_ids = list(payload["database"].keys())
    class_to_idx = {label: index for index, label in enumerate(payload["labels"])}
    video_labels = [
        class_to_idx[payload["database"][video_id]["annotations"]["label"]]
        for video_id in video_ids
    ]
    skf = StratifiedKFold(n_splits=num_folds, random_state=seed, shuffle=True)

    report: dict[str, Any] = {
        "dataset": dataset,
        "seed": seed,
        "num_folds": num_folds,
        "folds": {},
    }
    if report_extra:
        report.update(report_extra)

    for fold_index, (train_indices, validation_indices) in enumerate(
        skf.split(video_ids, video_labels),
        start=1,
    ):
        training_ids = {video_ids[index] for index in train_indices}
        validation_ids = {video_ids[index] for index in validation_indices}
        fold_payload = make_fold_payload(payload, training_ids, validation_ids)
        output_path = output_dir / f"dataset_fold{fold_index}.json"
        write_json(fold_payload, output_path)
        report["folds"][f"fold{fold_index}"] = {
            "training": subset_counts(fold_payload).get("training", 0),
            "validation": subset_counts(fold_payload).get("validation", 0),
            "validation_label_counts": label_count_for_ids(payload, validation_ids),
        }
        print(
            f"Wrote {output_path}: "
            f"training={report['folds'][f'fold{fold_index}']['training']} "
            f"validation={report['folds'][f'fold{fold_index}']['validation']}"
        )
    return report


def annotate_stratified_group_random(
    payload: dict[str, Any],
    output_dir: Path,
    dataset: str,
    seed: int,
    num_folds: int,
    group_field: str = "subject_id",
    report_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from sklearn.model_selection import StratifiedGroupKFold

    validate_num_folds(num_folds)
    video_ids = list(payload["database"].keys())
    class_to_idx = {label: index for index, label in enumerate(payload["labels"])}
    video_labels = [
        class_to_idx[payload["database"][video_id]["annotations"]["label"]]
        for video_id in video_ids
    ]
    group_ids_by_video = subject_ids_for_payload(payload, field_name=group_field)
    video_groups = [group_ids_by_video[video_id] for video_id in video_ids]
    unique_groups = sorted(set(video_groups))
    if len(unique_groups) < num_folds:
        raise ValueError(
            f"--num-folds={num_folds} requires at least {num_folds} unique {group_field} values, "
            f"but only found {len(unique_groups)}."
        )

    splitter = StratifiedGroupKFold(n_splits=num_folds, random_state=seed, shuffle=True)
    report: dict[str, Any] = {
        "dataset": dataset,
        "seed": seed,
        "num_folds": num_folds,
        "group_field": group_field,
        "folds": {},
    }
    if report_extra:
        report.update(report_extra)

    try:
        split_iterator = splitter.split(video_ids, video_labels, groups=video_groups)
        for fold_index, (train_indices, validation_indices) in enumerate(
            split_iterator,
            start=1,
        ):
            training_ids = {video_ids[index] for index in train_indices}
            validation_ids = {video_ids[index] for index in validation_indices}
            training_groups = {group_ids_by_video[video_id] for video_id in training_ids}
            validation_groups = {group_ids_by_video[video_id] for video_id in validation_ids}
            overlapping_groups = sorted(training_groups & validation_groups)
            if overlapping_groups:
                preview = ", ".join(overlapping_groups[:10])
                suffix = (
                    ""
                    if len(overlapping_groups) <= 10
                    else f", ... and {len(overlapping_groups) - 10} more"
                )
                raise RuntimeError(
                    f"Fold {fold_index} has overlapping {group_field} values: {preview}{suffix}"
                )

            fold_payload = make_fold_payload(payload, training_ids, validation_ids)
            output_path = output_dir / f"dataset_fold{fold_index}.json"
            write_json(fold_payload, output_path)
            report["folds"][f"fold{fold_index}"] = {
                "training": subset_counts(fold_payload).get("training", 0),
                "validation": subset_counts(fold_payload).get("validation", 0),
                "training_groups": len(training_groups),
                "validation_groups": len(validation_groups),
                "validation_label_counts": label_count_for_ids(payload, validation_ids),
            }
            print(
                f"Wrote {output_path}: "
                f"training={report['folds'][f'fold{fold_index}']['training']} "
                f"validation={report['folds'][f'fold{fold_index}']['validation']} "
                f"training_groups={len(training_groups)} "
                f"validation_groups={len(validation_groups)}"
            )
    except ValueError as exc:
        raise ValueError(
            f"Could not build {dataset} grouped folds by {group_field}: {exc}"
        ) from exc

    return report
