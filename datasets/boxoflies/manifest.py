"""Box of Lies segment model, normalization helpers, and manifest JSON I/O."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from core.schema import Sample


JIMMY_FALLON = "Jimmy Fallon"
DEFAULT_BOXOFLIES_MANIFEST_NAME = "boxoflies_segments.json"
DEFAULT_BOXOFLIES_PLAYLIST_URL = (
    "https://www.youtube.com/watch?v=QhJIA8moL5s&list=PLykzf464sU99WZmHTXnkiXyk21LGN3B_X"
)
BOX_OF_LIES_LEADING_INDEX = re.compile(r"^\d+\.\s*", re.IGNORECASE)
BOX_OF_LIES_PAREN_SUFFIX = re.compile(r"\s*\([^)]*\)\s*$")
COMPACT_NON_ALNUM = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class BoxOfLiesSegment:
    label: str
    video_id: str
    source_media_name: str
    start_ms: int
    end_ms: int
    speaker_role: str
    subject_key: str
    source_youtube_id: str | None = None
    source_video_path: Path | None = None
    clip_path: Path | None = None


def normalize_text(value: object) -> str:
    return " ".join(str(value).strip().split())


def compact_name(value: str) -> str:
    return COMPACT_NON_ALNUM.sub("", value.lower())


def canonical_boxoflies_title(value: str) -> str:
    title = BOX_OF_LIES_LEADING_INDEX.sub("", Path(value).stem)
    title = BOX_OF_LIES_PAREN_SUFFIX.sub("", title)
    return normalize_text(title)


def compact_boxoflies_title_key(value: str) -> str:
    return compact_name(canonical_boxoflies_title(value))


def normalize_boxoflies_label(value: str, source_path: Path) -> str:
    label_key = compact_name(normalize_text(value))
    if label_key in {"truthful", "truth", "true"}:
        return "Truthful"
    if label_key in {"lie", "deceptive", "deception", "lying"}:
        return "Deceptive"
    raise ValueError(f"Unknown Box of Lies veracity label {value!r} in {source_path.name}.")


def subject_ids_for_segments(segments: list[BoxOfLiesSegment]) -> dict[str, str]:
    subject_keys = sorted({segment.subject_key for segment in segments})
    width = max(3, len(str(len(subject_keys))))
    subject_id_by_key = {
        subject_key: f"{index:0{width}d}"
        for index, subject_key in enumerate(subject_keys, start=1)
    }
    return {
        segment.video_id: subject_id_by_key[segment.subject_key]
        for segment in segments
    }


def as_clip_samples(segments: list[BoxOfLiesSegment]) -> list[Sample]:
    samples: list[Sample] = []
    for segment in segments:
        if segment.clip_path is None:
            raise ValueError(f"Box of Lies segment {segment.video_id} is missing clip_path.")
        samples.append(
            Sample(
                label=segment.label,
                video_id=segment.video_id,
                video_path=segment.clip_path,
                audio_path=segment.clip_path,
            )
        )
    return samples


def as_source_samples(segments: list[BoxOfLiesSegment]) -> list[Sample]:
    samples: list[Sample] = []
    for segment in segments:
        if segment.source_video_path is None:
            raise ValueError(
                f"Box of Lies segment {segment.video_id} is missing source_video_path."
            )
        samples.append(
            Sample(
                label=segment.label,
                video_id=segment.video_id,
                video_path=segment.source_video_path,
                audio_path=segment.source_video_path,
            )
        )
    return samples


def resolve_manifest_record_path(value: object, dataset_root: Path) -> Path | None:
    text = normalize_text(value)
    if not text:
        return None
    path = Path(text)
    if path.is_absolute():
        return path
    return dataset_root / path


def manifest_path_value(path: Path | None, dataset_root: Path) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(dataset_root))
    except ValueError:
        return str(path)


def segment_to_manifest_record(segment: BoxOfLiesSegment, dataset_root: Path) -> dict[str, object]:
    return {
        "label": segment.label,
        "video_id": segment.video_id,
        "source_media_name": segment.source_media_name,
        "start_ms": segment.start_ms,
        "end_ms": segment.end_ms,
        "speaker_role": segment.speaker_role,
        "subject_key": segment.subject_key,
        "source_youtube_id": segment.source_youtube_id,
        "source_video_path": manifest_path_value(segment.source_video_path, dataset_root),
        "clip_path": manifest_path_value(segment.clip_path, dataset_root),
    }


def build_boxoflies_manifest(
    segments: list[BoxOfLiesSegment],
    dataset_root: Path,
    playlist_url: str = DEFAULT_BOXOFLIES_PLAYLIST_URL,
) -> dict[str, object]:
    return {
        "dataset": "boxoflies",
        "playlist_url": playlist_url,
        "clips": [segment_to_manifest_record(segment, dataset_root) for segment in segments],
    }


def write_boxoflies_manifest(
    segments: list[BoxOfLiesSegment],
    manifest_path: Path,
    dataset_root: Path,
    playlist_url: str = DEFAULT_BOXOFLIES_PLAYLIST_URL,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_boxoflies_manifest(segments, dataset_root, playlist_url=playlist_url)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_boxoflies_manifest(manifest_path: Path, dataset_root: Path) -> list[BoxOfLiesSegment]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("dataset") not in {None, "boxoflies"}:
        raise ValueError(f"{manifest_path} is not a Box of Lies manifest.")

    records = payload.get("clips")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{manifest_path} does not contain a non-empty clips list.")

    segments: list[BoxOfLiesSegment] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{manifest_path} has an invalid clip entry: {record!r}")
        video_id = normalize_text(record.get("video_id", ""))
        source_media_name = normalize_text(record.get("source_media_name", ""))
        speaker_role = normalize_text(record.get("speaker_role", ""))
        subject_key = normalize_text(record.get("subject_key", ""))
        if not video_id or not source_media_name or not speaker_role or not subject_key:
            raise ValueError(f"{manifest_path} has an incomplete clip entry: {record!r}")

        segments.append(
            BoxOfLiesSegment(
                label=normalize_boxoflies_label(str(record.get("label", "")), manifest_path),
                video_id=video_id,
                source_media_name=source_media_name,
                start_ms=int(record.get("start_ms")),
                end_ms=int(record.get("end_ms")),
                speaker_role=speaker_role,
                subject_key=subject_key,
                source_youtube_id=normalize_text(record.get("source_youtube_id", "")) or None,
                source_video_path=resolve_manifest_record_path(
                    record.get("source_video_path"), dataset_root
                ),
                clip_path=resolve_manifest_record_path(record.get("clip_path"), dataset_root),
            )
        )
    return segments
