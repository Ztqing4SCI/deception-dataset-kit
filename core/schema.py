"""Core data models, layout constants, and dataset JSON helpers."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any


LABELS = ("Truthful", "Deceptive")
VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".wmv", ".mpeg", ".mpg"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg"}

VISUAL_DIR_NAME = "visual"
AUDIO_DIR_NAME = "audio"
FRAME_DIR_NAME = f"{VISUAL_DIR_NAME}/frames"
FACE_DIR_NAME = f"{VISUAL_DIR_NAME}/faces"
WAVEFORM_DIR_NAME = f"{AUDIO_DIR_NAME}/waveforms"
SPECTROGRAM_DIR_NAME = f"{AUDIO_DIR_NAME}/spectrograms"

FULL_ANNOTATION_NAME = "dataset.json"
REPORT_NAME = "split_report.json"


@dataclass(frozen=True)
class Sample:
    label: str
    video_id: str
    video_path: Path
    audio_path: Path


def resolve_case_insensitive(path: Path) -> Path:
    if path.exists():
        return path
    if not path.parent.is_dir():
        return path
    matches = [item for item in path.parent.iterdir() if item.name.lower() == path.name.lower()]
    if len(matches) == 1:
        return matches[0]
    return path


def unique_video_id(stem: str, label: str, used_ids: set[str]) -> str:
    candidates = [stem, f"{label}_{stem}"]
    for candidate in candidates:
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate

    index = 2
    while True:
        candidate = f"{label}_{stem}_{index}"
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate
        index += 1


def collect_labeled_clips(
    dataset_root: Path,
    dataset_name: str,
    audio_path_builder: Callable[[Path, str, Path], Path] | None = None,
) -> list[Sample]:
    """Collect videos organized under <dataset_root>/Clips/<Truthful|Deceptive>/."""
    clips_root = dataset_root / "Clips"
    samples: list[Sample] = []
    used_ids: set[str] = set()
    missing_audio: list[Path] = []

    for label in LABELS:
        clip_dir = clips_root / label
        if not clip_dir.is_dir():
            raise FileNotFoundError(f"Missing clip directory: {clip_dir}")

        video_paths = [
            item
            for item in sorted(clip_dir.iterdir())
            if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS
        ]
        for video_path in video_paths:
            audio_path = (
                audio_path_builder(dataset_root, label, video_path)
                if audio_path_builder is not None
                else video_path
            )
            if audio_path_builder is not None and not audio_path.is_file():
                missing_audio.append(audio_path)
            samples.append(
                Sample(
                    label=label,
                    video_id=unique_video_id(video_path.stem, label, used_ids),
                    video_path=video_path,
                    audio_path=audio_path,
                )
            )

    if not samples:
        raise RuntimeError(f"No videos found under: {clips_root}")
    if missing_audio:
        preview = "\n".join(str(path) for path in missing_audio[:10])
        suffix = "" if len(missing_audio) <= 10 else f"\n... and {len(missing_audio) - 10} more"
        raise FileNotFoundError(f"Missing {dataset_name} audio files:\n{preview}{suffix}")
    return samples


def build_dataset_payload(
    samples: list[Sample],
    subject_ids: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    subject_ids = subject_ids or {}
    database: dict[str, Any] = {}
    for sample in samples:
        annotations: dict[str, Any] = {"label": sample.label}
        if sample.video_id in subject_ids:
            annotations["subject_id"] = str(subject_ids[sample.video_id])
        database[sample.video_id] = {
            "subset": "validation",
            "annotations": annotations,
        }
    return {"labels": list(LABELS), "database": database}


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def validate_annotation_payload(payload: dict[str, Any], source_path: Path) -> None:
    if "labels" not in payload or "database" not in payload:
        raise ValueError(f"{source_path} must include top-level labels and database fields.")
    if not isinstance(payload["database"], dict) or not payload["database"]:
        raise ValueError(f"{source_path} has an empty or invalid database field.")
    for video_id, item in payload["database"].items():
        if not isinstance(item, dict) or "annotations" not in item:
            raise ValueError(f"Database item {video_id!r} is missing annotations.")
        if "label" not in item["annotations"]:
            raise ValueError(f"Database item {video_id!r} is missing annotations.label.")


def load_base_payload(dataset_json: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = load_json(dataset_json)
    validate_annotation_payload(payload, dataset_json)
    return payload


def make_full_validation_payload(base_payload: dict[str, Any]) -> dict[str, Any]:
    payload = deepcopy(base_payload)
    for item in payload["database"].values():
        item["subset"] = "validation"
    return payload
