"""ELAN .eaf annotation parsing and speaker role inference for Box of Lies."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from xml.etree import ElementTree as ET

from core.schema import VIDEO_EXTENSIONS
from datasets.boxoflies.manifest import (
    BOX_OF_LIES_PAREN_SUFFIX,
    JIMMY_FALLON,
    BoxOfLiesSegment,
    compact_name,
    normalize_boxoflies_label,
    normalize_text,
)
from datasets.boxoflies.video_map import (
    DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME,
    BoxOfLiesVideoMap,
    looks_like_video_reference,
)


BOX_OF_LIES_EAF_PATTERN = re.compile(r"^(?P<index>\d+)\.BoL\.An\.Tr$", re.IGNORECASE)
BOX_OF_LIES_GUEST_PREFIX = re.compile(r"^(?:\d+\.\s*)?Box of Lies with\s+", re.IGNORECASE)
BOX_OF_LIES_PART_SUFFIX = re.compile(r"\s*(?:--\s*)?Part\s+\d+\s*$", re.IGNORECASE)


def parse_conversation_index(eaf_path: Path) -> int:
    match = BOX_OF_LIES_EAF_PATTERN.match(eaf_path.stem)
    if match is None:
        raise ValueError(
            f"Invalid Box of Lies annotation file name {eaf_path.name!r}. "
            "Expected names like 1.BoL.An.Tr.eaf."
        )
    return int(match.group("index"))


def media_filename_from_eaf(root: ET.Element, source_path: Path) -> str:
    header = root.find("HEADER")
    media_descriptor = header.find("MEDIA_DESCRIPTOR") if header is not None else None
    if media_descriptor is None:
        raise ValueError(f"{source_path.name} is missing HEADER/MEDIA_DESCRIPTOR.")

    relative_name = Path(media_descriptor.attrib.get("RELATIVE_MEDIA_URL", "")).name
    media_name = relative_name or Path(media_descriptor.attrib.get("MEDIA_URL", "")).name
    if not media_name:
        raise ValueError(f"{source_path.name} does not point to a source media file.")
    return media_name


def parse_guest_name_from_media_name(media_name: str) -> str:
    guest = Path(media_name).stem
    guest = BOX_OF_LIES_GUEST_PREFIX.sub("", guest)
    guest = BOX_OF_LIES_PAREN_SUFFIX.sub("", guest)
    guest = BOX_OF_LIES_PART_SUFFIX.sub("", guest)
    guest = normalize_text(guest)
    if not guest:
        raise ValueError(f"Could not derive guest name from media file {media_name!r}.")
    return guest


def time_slots_by_id(root: ET.Element, source_path: Path) -> dict[str, int]:
    time_order = root.find("TIME_ORDER")
    if time_order is None:
        raise ValueError(f"{source_path.name} is missing TIME_ORDER.")
    slots: dict[str, int] = {}
    for slot in time_order.findall("TIME_SLOT"):
        slot_id = slot.attrib.get("TIME_SLOT_ID")
        slot_value = slot.attrib.get("TIME_VALUE")
        if slot_id is None or slot_value is None:
            continue
        slots[slot_id] = int(slot_value)
    if not slots:
        raise ValueError(f"{source_path.name} has no readable TIME_SLOT values.")
    return slots


def tier_intervals(
    root: ET.Element,
    tier_id: str,
    slots: dict[str, int],
) -> list[tuple[int, int, str]]:
    tier = root.find(f"TIER[@TIER_ID='{tier_id}']")
    if tier is None:
        return []
    intervals: list[tuple[int, int, str]] = []
    for annotation in tier.findall("./ANNOTATION/ALIGNABLE_ANNOTATION"):
        start_slot = annotation.attrib.get("TIME_SLOT_REF1")
        end_slot = annotation.attrib.get("TIME_SLOT_REF2")
        if start_slot not in slots or end_slot not in slots:
            continue
        value = normalize_text(annotation.findtext("ANNOTATION_VALUE", ""))
        intervals.append((slots[start_slot], slots[end_slot], value))
    return intervals


def overlap_ms(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def role_overlap_scores(
    start_ms: int,
    end_ms: int,
    intervals: Iterable[tuple[int, int, str]],
) -> dict[str, int]:
    scores = {"Host": 0, "Guest": 0}
    for item_start, item_end, role in intervals:
        if role not in scores:
            continue
        scores[role] += overlap_ms(start_ms, end_ms, item_start, item_end)
    return scores


def verbal_overlap_scores(
    start_ms: int,
    end_ms: int,
    host_intervals: Iterable[tuple[int, int, str]],
    guest_intervals: Iterable[tuple[int, int, str]],
) -> dict[str, int]:
    return {
        "Host": sum(
            overlap_ms(start_ms, end_ms, item_start, item_end)
            for item_start, item_end, _ in host_intervals
        ),
        "Guest": sum(
            overlap_ms(start_ms, end_ms, item_start, item_end)
            for item_start, item_end, _ in guest_intervals
        ),
    }


def choose_role(scores: dict[str, int], source_path: Path, start_ms: int, end_ms: int) -> str | None:
    best_role = max(scores, key=scores.get)
    if scores[best_role] <= 0:
        return None
    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if len(sorted_scores) > 1 and sorted_scores[0][1] == sorted_scores[1][1]:
        raise ValueError(
            f"Could not disambiguate Box of Lies speaker for {source_path.name} "
            f"segment {start_ms}-{end_ms}ms."
        )
    return best_role


def infer_speaker_role(
    start_ms: int,
    end_ms: int,
    describer_intervals: list[tuple[int, int, str]],
    host_verbal_intervals: list[tuple[int, int, str]],
    guest_verbal_intervals: list[tuple[int, int, str]],
    source_path: Path,
) -> str:
    describer_role = choose_role(
        role_overlap_scores(start_ms, end_ms, describer_intervals),
        source_path,
        start_ms,
        end_ms,
    )
    if describer_role is not None:
        return describer_role

    verbal_role = choose_role(
        verbal_overlap_scores(start_ms, end_ms, host_verbal_intervals, guest_verbal_intervals),
        source_path,
        start_ms,
        end_ms,
    )
    if verbal_role is not None:
        return verbal_role

    raise ValueError(
        f"Could not infer Box of Lies speaker for {source_path.name} segment {start_ms}-{end_ms}ms."
    )


def build_video_indices(
    video_root: Path,
) -> tuple[dict[str, Path], dict[str, Path], dict[str, list[Path]]]:
    exact_index: dict[str, Path] = {}
    compact_index: dict[str, Path] = {}
    compact_collisions: dict[str, list[Path]] = {}

    for path in sorted(video_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        exact_key = path.name.lower()
        existing_exact = exact_index.get(exact_key)
        if existing_exact is not None and existing_exact != path:
            raise ValueError(f"Duplicate Box of Lies video file names under {video_root}: {path.name}")
        exact_index[exact_key] = path

        compact_key = compact_name(path.stem)
        existing_compact = compact_index.get(compact_key)
        if existing_compact is not None and existing_compact != path:
            compact_collisions.setdefault(compact_key, [existing_compact]).append(path)
            continue
        compact_index[compact_key] = path

    return exact_index, compact_index, compact_collisions


def resolve_youtube_id_video_path(
    youtube_id: str,
    video_root: Path,
    exact_index: dict[str, Path],
    compact_index: dict[str, Path],
    compact_collisions: dict[str, list[Path]],
) -> Path | None:
    for extension in sorted(VIDEO_EXTENSIONS):
        exact_match = exact_index.get(f"{youtube_id}{extension}".lower())
        if exact_match is not None:
            return exact_match

    compact_key = compact_name(youtube_id)
    if compact_key in compact_collisions:
        matches = [compact_index[compact_key], *compact_collisions[compact_key]]
        preview = ", ".join(str(match) for match in matches[:5])
        suffix = "" if len(matches) <= 5 else f", ... and {len(matches) - 5} more"
        raise ValueError(
            f"Ambiguous Box of Lies video matches for YouTube ID {youtube_id!r} under {video_root}: "
            f"{preview}{suffix}"
        )
    return compact_index.get(compact_key)


def resolve_source_video_path(
    media_name: str,
    video_root: Path,
    exact_index: dict[str, Path],
    compact_index: dict[str, Path],
    compact_collisions: dict[str, list[Path]],
    video_map: BoxOfLiesVideoMap | None = None,
) -> Path:
    exact_match = exact_index.get(media_name.lower())
    if exact_match is not None:
        return exact_match

    compact_key = compact_name(Path(media_name).stem)
    if compact_key in compact_collisions:
        matches = [compact_index[compact_key], *compact_collisions[compact_key]]
        preview = ", ".join(str(match) for match in matches[:5])
        suffix = "" if len(matches) <= 5 else f", ... and {len(matches) - 5} more"
        raise ValueError(
            f"Ambiguous Box of Lies video matches for {media_name!r} under {video_root}: "
            f"{preview}{suffix}"
        )

    compact_match = compact_index.get(compact_key)
    if compact_match is not None:
        return compact_match

    if video_map is not None:
        reference = video_map.resolve_reference(media_name)
        if reference is not None:
            if looks_like_video_reference(reference):
                mapped_path = Path(reference).expanduser()
                if mapped_path.is_file():
                    return mapped_path
                raise FileNotFoundError(
                    f"Box of Lies video map maps {media_name!r} to video file {mapped_path}, "
                    "which does not exist."
                )
            mapped_path = resolve_youtube_id_video_path(
                reference,
                video_root,
                exact_index,
                compact_index,
                compact_collisions,
            )
            if mapped_path is not None:
                return mapped_path
            raise FileNotFoundError(
                f"Box of Lies video map maps {media_name!r} to YouTube ID {reference!r}, but no "
                f"matching video file was found under {video_root} (expected {reference}.mp4)."
            )

    raise FileNotFoundError(
        f"Could not find Box of Lies source video {media_name!r} under {video_root}: no video "
        "file matches this title and no title map entry resolves it."
    )


def boxoflies_video_resolution_hint(video_map: BoxOfLiesVideoMap | None) -> str:
    base = (
        "Box of Lies EAF annotations reference playlist titles, while downloaded full videos are "
        "named <youtube_id>.mp4. "
    )
    if video_map is not None and video_map.source_paths:
        loaded = ", ".join(str(path) for path in video_map.source_paths)
        return (
            base
            + f"Loaded title map(s): {loaded}. Add the unresolved titles to --video-map "
            "as a JSON object {\"<EAF media title>\": \"<YouTube ID or video path>\"}, or "
            f"regenerate {DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME} with `python . download boxoflies`."
        )
    return (
        base
        + "Provide a title map with --video-map <json> (a JSON object mapping each EAF media "
        "title to its YouTube ID or video path), run `python . download boxoflies` to persist "
        f"{DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME}, or place title-named video files under the video root."
    )


def segment_id(conversation_index: int, utterance_index: int, speaker_role: str) -> str:
    return f"bol_{conversation_index:02d}_{speaker_role.lower()}_{utterance_index:03d}"


def collect_boxoflies_segments(
    annotations_dir: Path,
    video_root: Path | None = None,
    video_map: BoxOfLiesVideoMap | None = None,
) -> list[BoxOfLiesSegment]:
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"Box of Lies annotation directory not found: {annotations_dir}")

    exact_index: dict[str, Path] = {}
    compact_index: dict[str, Path] = {}
    compact_collisions: dict[str, list[Path]] = {}
    if video_root is not None:
        if not video_root.is_dir():
            raise FileNotFoundError(f"Box of Lies video directory not found: {video_root}")
        exact_index, compact_index, compact_collisions = build_video_indices(video_root)

    segments: list[BoxOfLiesSegment] = []
    unresolved_media: dict[str, str] = {}
    eaf_paths = sorted(annotations_dir.glob("*.eaf"))
    if not eaf_paths:
        raise RuntimeError(f"No EAF files found under: {annotations_dir}")

    for eaf_path in eaf_paths:
        conversation_index = parse_conversation_index(eaf_path)
        root = ET.parse(eaf_path).getroot()
        media_name = media_filename_from_eaf(root, eaf_path)
        source_video_path = None
        if video_root is not None and media_name not in unresolved_media:
            try:
                source_video_path = resolve_source_video_path(
                    media_name,
                    video_root,
                    exact_index,
                    compact_index,
                    compact_collisions,
                    video_map=video_map,
                )
            except FileNotFoundError as exc:
                unresolved_media[media_name] = str(exc)
        guest_name = parse_guest_name_from_media_name(media_name)
        slots = time_slots_by_id(root, eaf_path)
        veracity_intervals = [
            (start_ms, end_ms, normalize_boxoflies_label(value, eaf_path))
            for start_ms, end_ms, value in tier_intervals(root, "Veracity_description", slots)
            if value
        ]
        describer_intervals = [
            (start_ms, end_ms, normalize_text(role))
            for start_ms, end_ms, role in tier_intervals(root, "Describer_Object", slots)
            if role
        ]
        host_verbal_intervals = [
            (start_ms, end_ms, transcript)
            for start_ms, end_ms, transcript in tier_intervals(root, "Host_verbal", slots)
            if transcript and transcript != "."
        ]
        guest_verbal_intervals = [
            (start_ms, end_ms, transcript)
            for start_ms, end_ms, transcript in tier_intervals(root, "Guest_verbal", slots)
            if transcript and transcript != "."
        ]

        if not veracity_intervals:
            raise ValueError(f"{eaf_path.name} does not contain any veracity annotations.")

        for utterance_index, (start_ms, end_ms, label) in enumerate(veracity_intervals, start=1):
            if end_ms <= start_ms:
                raise ValueError(
                    f"{eaf_path.name} has a non-positive Box of Lies segment duration: "
                    f"{start_ms}-{end_ms}ms."
                )
            speaker_role = infer_speaker_role(
                start_ms,
                end_ms,
                describer_intervals,
                host_verbal_intervals,
                guest_verbal_intervals,
                eaf_path,
            )
            subject_key = JIMMY_FALLON if speaker_role == "Host" else guest_name
            segments.append(
                BoxOfLiesSegment(
                    label=label,
                    video_id=segment_id(conversation_index, utterance_index, speaker_role),
                    source_media_name=media_name,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    speaker_role=speaker_role,
                    subject_key=subject_key,
                    source_video_path=source_video_path,
                )
            )

    if unresolved_media:
        details = "\n".join(f"- {message}" for message in unresolved_media.values())
        hint = boxoflies_video_resolution_hint(video_map)
        raise FileNotFoundError(
            f"Could not resolve {len(unresolved_media)} Box of Lies source video(s) under "
            f"{video_root}:\n{details}\nHint: {hint}"
        )

    return segments
