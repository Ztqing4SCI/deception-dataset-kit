"""Title -> YouTube ID maps for Box of Lies direct full-video conversion.

Downloaded full videos are stored as ``<youtube_id>.mp4`` while the ELAN
annotations reference YouTube playlist titles.  The downloader persists the
title -> YouTube ID mapping next to the manifest so the manifest-free fallback
in ``convert boxoflies`` can resolve the real download layout.  Users can also
provide their own mapping with ``--video-map``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from core.schema import VIDEO_EXTENSIONS
from datasets.boxoflies.manifest import (
    DEFAULT_BOXOFLIES_PLAYLIST_URL,
    BoxOfLiesSegment,
    compact_boxoflies_title_key,
    normalize_text,
)


DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME = "boxoflies_video_sources.json"


def looks_like_video_reference(value: str) -> bool:
    """Return True when a map value denotes a video file path instead of a YouTube ID."""
    text = value.strip()
    if not text:
        return False
    return (
        Path(text).suffix.lower() in VIDEO_EXTENSIONS
        or "/" in text
        or "\\" in text
    )


def video_source_records(segments: Iterable[BoxOfLiesSegment]) -> list[dict[str, str]]:
    """Collect unique ``source_media_name -> source_youtube_id`` pairs from segments."""
    youtube_id_by_media: dict[str, str] = {}
    for segment in segments:
        youtube_id = normalize_text(segment.source_youtube_id or "")
        if not youtube_id:
            continue
        media_name = normalize_text(segment.source_media_name)
        existing = youtube_id_by_media.get(media_name)
        if existing is not None and existing != youtube_id:
            raise ValueError(
                f"Conflicting Box of Lies YouTube IDs for {media_name!r}: "
                f"{existing!r} vs {youtube_id!r}."
            )
        youtube_id_by_media[media_name] = youtube_id
    return [
        {"source_media_name": media_name, "source_youtube_id": youtube_id}
        for media_name, youtube_id in youtube_id_by_media.items()
    ]


def build_boxoflies_video_sources(
    segments: Iterable[BoxOfLiesSegment],
    playlist_url: str = DEFAULT_BOXOFLIES_PLAYLIST_URL,
) -> dict[str, object]:
    return {
        "dataset": "boxoflies",
        "playlist_url": playlist_url,
        "sources": video_source_records(segments),
    }


def write_boxoflies_video_sources(
    segments: Iterable[BoxOfLiesSegment],
    sources_path: Path,
    playlist_url: str = DEFAULT_BOXOFLIES_PLAYLIST_URL,
) -> bool:
    """Persist title -> YouTube ID aliases; return True when a map file was written."""
    payload = build_boxoflies_video_sources(segments, playlist_url=playlist_url)
    if not payload["sources"]:
        return False
    sources_path.parent.mkdir(parents=True, exist_ok=True)
    sources_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return True


def _normalize_map_reference(reference: str, map_path: Path) -> str:
    if not looks_like_video_reference(reference):
        return reference
    path = Path(reference).expanduser()
    if not path.is_absolute():
        path = (map_path.parent / path).resolve()
    return str(path)


def _records_from_sources_payload(payload: dict[str, object], map_path: Path) -> list[tuple[str, str]]:
    entries = payload.get("sources")
    if not isinstance(entries, list):
        raise ValueError(f"{map_path} has an invalid Box of Lies video map: 'sources' must be a list.")
    records: list[tuple[str, str]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"{map_path} has an invalid Box of Lies video map entry: {entry!r}")
        media_name = normalize_text(
            entry.get("source_media_name") or entry.get("media_name") or entry.get("title") or ""
        )
        reference = normalize_text(
            entry.get("source_youtube_id") or entry.get("youtube_id") or ""
        )
        if not media_name or not reference:
            raise ValueError(f"{map_path} has an incomplete Box of Lies video map entry: {entry!r}")
        records.append((media_name, _normalize_map_reference(reference, map_path)))
    return records


def load_boxoflies_video_map(path: Path) -> dict[str, str]:
    """Load title -> YouTube ID (or video path) mappings from JSON.

    Accepted shapes are the persisted ``boxoflies_video_sources.json``, a Box of
    Lies manifest (``boxoflies_segments.json``), or a flat JSON object mapping
    EAF media titles to YouTube IDs or video paths.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid Box of Lies video map JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"{path} must contain a JSON object mapping titles to YouTube IDs, "
            "a boxoflies_video_sources.json, or a boxoflies_segments.json manifest."
        )

    records: list[tuple[str, str]] = []
    if "sources" in payload:
        records = _records_from_sources_payload(payload, path)
    elif "clips" in payload:
        clips = payload.get("clips")
        if not isinstance(clips, list):
            raise ValueError(f"{path} has an invalid Box of Lies manifest: 'clips' must be a list.")
        for entry in clips:
            if not isinstance(entry, dict):
                raise ValueError(f"{path} has an invalid Box of Lies manifest clip entry: {entry!r}")
            media_name = normalize_text(entry.get("source_media_name", ""))
            reference = normalize_text(entry.get("source_youtube_id", ""))
            if not media_name or not reference:
                continue
            records.append((media_name, _normalize_map_reference(reference, path)))
    else:
        if payload.get("dataset") == "boxoflies":
            raise ValueError(
                f"{path} is a Box of Lies metadata file without usable video map entries "
                "(expected 'sources' or 'clips')."
            )
        for key, value in payload.items():
            if not isinstance(value, str):
                raise ValueError(
                    f"{path} has an invalid video map value for {key!r}: "
                    "expected a YouTube ID or video path string."
                )
            media_name = normalize_text(key)
            reference = normalize_text(value)
            if not media_name or not reference:
                raise ValueError(f"{path} has an empty video map title or reference.")
            records.append((media_name, _normalize_map_reference(reference, path)))

    mapping: dict[str, str] = {}
    for media_name, reference in records:
        existing = mapping.get(media_name)
        if existing is not None and existing != reference:
            raise ValueError(
                f"{path} maps Box of Lies title {media_name!r} to conflicting references: "
                f"{existing!r} vs {reference!r}."
            )
        mapping[media_name] = reference
    if not mapping:
        raise ValueError(f"{path} does not contain any Box of Lies title mappings.")
    return mapping


@dataclass(frozen=True)
class BoxOfLiesVideoMap:
    """Lookup from EAF media titles to YouTube IDs or absolute video paths."""

    lookup: Mapping[str, str]
    source_paths: tuple[Path, ...]

    def resolve_reference(self, media_name: str) -> str | None:
        return self.lookup.get(compact_boxoflies_title_key(media_name))


def build_video_map_layers(mappings: Iterable[Mapping[str, str]]) -> dict[str, str]:
    """Merge raw title maps in priority order (later layers override earlier ones)."""
    lookup: dict[str, str] = {}
    for mapping in mappings:
        layer: dict[str, str] = {}
        for media_name, reference in mapping.items():
            key = compact_boxoflies_title_key(media_name)
            if not key:
                raise ValueError(f"Box of Lies video map title {media_name!r} has no usable title key.")
            existing = layer.get(key)
            if existing is not None and existing != reference:
                raise ValueError(
                    f"Ambiguous Box of Lies video map: {media_name!r} conflicts with another "
                    f"title that normalizes to the same key ({existing!r} vs {reference!r})."
                )
            layer[key] = reference
        lookup.update(layer)
    return lookup


def load_boxoflies_video_map_layers(paths: Iterable[Path]) -> BoxOfLiesVideoMap:
    """Load map files in priority order; later files override earlier entries."""
    lookup: dict[str, str] = {}
    used_paths: list[Path] = []
    for path in paths:
        mapping = load_boxoflies_video_map(path)
        lookup.update(build_video_map_layers([mapping]))
        used_paths.append(path)
    return BoxOfLiesVideoMap(lookup=lookup, source_paths=tuple(used_paths))
