"""Download Box of Lies source videos, cut utterance clips, and write a manifest."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path

from core.media.ffmpeg import (
    DEFAULT_SOURCE_FORMAT,
    SourceDownloadResult,
    compact_message,
    cut_clip_with_ffmpeg,
    download_youtube_video,
    missing_command_message,
    normalize_overwrite_args,
    prefer_system_ffmpeg,
    print_counter,
    resolve_executable,
    resolve_yt_dlp,
    validate_media,
)
from datasets.boxoflies.eaf import collect_boxoflies_segments
from datasets.boxoflies.manifest import (
    DEFAULT_BOXOFLIES_MANIFEST_NAME,
    DEFAULT_BOXOFLIES_PLAYLIST_URL,
    BoxOfLiesSegment,
    compact_boxoflies_title_key,
    load_boxoflies_manifest,
    write_boxoflies_manifest,
)
from datasets.boxoflies.video_map import (
    DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME,
    write_boxoflies_video_sources,
)


@dataclass(frozen=True)
class PlaylistEntry:
    yt_id: str
    title: str
    web_url: str


@dataclass(frozen=True)
class ClipResult:
    video_id: str
    yt_id: str
    label: str
    output_file: str
    status: str
    message: str


def resolve_runtime_paths(args: argparse.Namespace) -> None:
    args.ffmpeg_explicit = args.ffmpeg is not None
    args.ffprobe_explicit = args.ffprobe is not None
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.annotations_dir = (
        args.annotations_dir.expanduser().resolve()
        if args.annotations_dir is not None
        else args.dataset_root / "annotations"
    )
    args.source_dir = (
        args.source_dir.expanduser().resolve()
        if args.source_dir is not None
        else args.dataset_root / "videos"
    )
    args.clips_dir = (
        args.clips_dir.expanduser().resolve()
        if args.clips_dir is not None
        else args.dataset_root / "Clips"
    )
    args.manifest = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else args.dataset_root / DEFAULT_BOXOFLIES_MANIFEST_NAME
    )
    args.yt_dlp = resolve_yt_dlp(args.yt_dlp)
    args.ffmpeg = resolve_executable("ffmpeg", args.ffmpeg)
    args.ffprobe = resolve_executable("ffprobe", args.ffprobe)


def read_playlist_entries(yt_dlp: list[str], playlist_url: str) -> list[PlaylistEntry]:
    command = [
        *yt_dlp,
        "--no-update",
        "--no-warnings",
        "--flat-playlist",
        "--dump-single-json",
        playlist_url,
    ]
    try:
        proc = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise RuntimeError(
            missing_command_message(
                command,
                hint="Install yt-dlp in the current environment or pass --yt-dlp /path/to/yt-dlp.",
            )
        ) from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"Could not read Box of Lies playlist metadata: {compact_message(proc.stderr or proc.stdout)}"
        )

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("yt-dlp returned invalid Box of Lies playlist JSON.") from exc

    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("Box of Lies playlist JSON does not contain any entries.")

    playlist_entries: list[PlaylistEntry] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        yt_id = str(entry.get("id", "")).strip()
        title = " ".join(str(entry.get("title", "")).split())
        if not yt_id or not title:
            continue
        playlist_entries.append(
            PlaylistEntry(
                yt_id=yt_id,
                title=title,
                web_url=f"https://www.youtube.com/watch?v={yt_id}",
            )
        )
    if not playlist_entries:
        raise RuntimeError("Box of Lies playlist metadata did not contain usable entries.")
    return playlist_entries


def build_playlist_index(entries: list[PlaylistEntry]) -> dict[str, PlaylistEntry]:
    entry_by_key: dict[str, PlaylistEntry] = {}
    collisions: dict[str, list[PlaylistEntry]] = {}
    for entry in entries:
        key = compact_boxoflies_title_key(entry.title)
        existing = entry_by_key.get(key)
        if existing is not None and existing.yt_id != entry.yt_id:
            collisions.setdefault(key, [existing]).append(entry)
            continue
        entry_by_key[key] = entry

    if collisions:
        preview_parts = [
            f"{key}: {', '.join(item.title for item in values)}"
            for key, values in list(collisions.items())[:5]
        ]
        preview = "; ".join(preview_parts)
        suffix = "" if len(collisions) <= 5 else f"; ... and {len(collisions) - 5} more"
        raise ValueError(f"Ambiguous Box of Lies playlist titles after normalization: {preview}{suffix}")
    return entry_by_key


def match_segments_to_playlist(
    segments: list[BoxOfLiesSegment],
    entries: list[PlaylistEntry],
    source_dir: Path,
    clips_dir: Path,
) -> list[BoxOfLiesSegment]:
    entry_by_key = build_playlist_index(entries)
    matched: list[BoxOfLiesSegment] = []
    missing_titles: list[str] = []

    for segment in segments:
        title_key = compact_boxoflies_title_key(segment.source_media_name)
        entry = entry_by_key.get(title_key)
        if entry is None:
            missing_titles.append(segment.source_media_name)
            continue
        matched.append(
            replace(
                segment,
                source_youtube_id=entry.yt_id,
                source_video_path=source_dir / f"{entry.yt_id}.mp4",
                clip_path=clips_dir / segment.label / f"{segment.video_id}.mp4",
            )
        )

    if missing_titles:
        preview = "\n".join(sorted(set(missing_titles))[:10])
        suffix = "" if len(set(missing_titles)) <= 10 else f"\n... and {len(set(missing_titles)) - 10} more"
        raise ValueError(
            "Could not match Box of Lies annotations to playlist entries for:\n"
            f"{preview}{suffix}"
        )

    return matched


def rebase_manifest_segments(
    segments: list[BoxOfLiesSegment],
    source_dir: Path,
    clips_dir: Path,
) -> list[BoxOfLiesSegment]:
    rebased: list[BoxOfLiesSegment] = []
    for segment in segments:
        updated = segment
        if segment.source_youtube_id is not None:
            updated = replace(
                updated,
                source_video_path=source_dir / f"{segment.source_youtube_id}.mp4",
            )
        updated = replace(
            updated,
            clip_path=clips_dir / segment.label / f"{segment.video_id}.mp4",
        )
        rebased.append(updated)
    return rebased


def ensure_manifest_segments(args: argparse.Namespace) -> list[BoxOfLiesSegment]:
    if args.manifest.is_file() and not args.refresh_manifest:
        manifest_segments = rebase_manifest_segments(
            load_boxoflies_manifest(args.manifest, args.dataset_root),
            source_dir=args.source_dir,
            clips_dir=args.clips_dir,
        )
    else:
        raw_segments = collect_boxoflies_segments(args.annotations_dir)
        playlist_entries = read_playlist_entries(args.yt_dlp, args.playlist_url)
        manifest_segments = rebase_manifest_segments(
            match_segments_to_playlist(
                raw_segments,
                playlist_entries,
                source_dir=args.source_dir,
                clips_dir=args.clips_dir,
            ),
            source_dir=args.source_dir,
            clips_dir=args.clips_dir,
        )
        write_boxoflies_manifest(
            manifest_segments,
            manifest_path=args.manifest,
            dataset_root=args.dataset_root,
            playlist_url=args.playlist_url,
        )

    # Persist title -> YouTube ID aliases so manifest-free direct conversion can
    # resolve EAF playlist titles to the downloaded <youtube_id>.mp4 files.
    write_boxoflies_video_sources(
        manifest_segments,
        sources_path=args.dataset_root / DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME,
        playlist_url=args.playlist_url,
    )
    return manifest_segments


def select_segments(
    segments: list[BoxOfLiesSegment],
    only_video_ids: set[str],
    only_yt_ids: set[str],
    limit: int | None,
) -> list[BoxOfLiesSegment]:
    selected = [
        segment
        for segment in segments
        if (not only_video_ids or segment.video_id in only_video_ids)
        and (not only_yt_ids or segment.source_youtube_id in only_yt_ids)
    ]
    if limit is not None:
        selected = selected[:limit]
    return selected


def cut_segment_clip(args: argparse.Namespace, segment: BoxOfLiesSegment) -> ClipResult:
    if segment.source_video_path is None or segment.clip_path is None or segment.source_youtube_id is None:
        return ClipResult(
            video_id=segment.video_id,
            yt_id=segment.source_youtube_id or "",
            label=segment.label,
            output_file=str(segment.clip_path) if segment.clip_path is not None else "",
            status="error_manifest",
            message="segment is missing source_youtube_id, source_video_path, or clip_path",
        )

    source_validation = validate_media(args.ffprobe, segment.source_video_path)
    if not source_validation.ok:
        return ClipResult(
            video_id=segment.video_id,
            yt_id=segment.source_youtube_id,
            label=segment.label,
            output_file=str(segment.clip_path),
            status="error_source_video",
            message=f"{segment.source_video_path}: {source_validation.message}",
        )

    status, message = cut_clip_with_ffmpeg(
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        input_value=str(segment.source_video_path),
        output_path=segment.clip_path,
        start_seconds=segment.start_ms / 1000.0,
        duration_seconds=(segment.end_ms - segment.start_ms) / 1000.0,
        overwrite=args.overwrite_clips,
        preset=args.preset,
        crf=args.crf,
        audio_bitrate=args.audio_bitrate,
        duration_tolerance=args.duration_tolerance,
        existing_message="clip already exists",
    )
    return ClipResult(
        video_id=segment.video_id,
        yt_id=segment.source_youtube_id,
        label=segment.label,
        output_file=str(segment.clip_path),
        status=status,
        message=message,
    )


def add_download_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=("all", "videos", "clips"), default="all")
    parser.add_argument(
        "--dataset-root",
        required=True,
        type=Path,
        help="Box of Lies dataset root containing annotations/ and README_data_sharing.txt.",
    )
    parser.add_argument(
        "--annotations-dir",
        default=None,
        type=Path,
        help="Annotation directory. Defaults to <dataset-root>/annotations.",
    )
    parser.add_argument(
        "--source-dir",
        default=None,
        type=Path,
        help="Directory for downloaded full videos. Defaults to <dataset-root>/videos.",
    )
    parser.add_argument(
        "--clips-dir",
        default=None,
        type=Path,
        help="Directory for cut clips. Defaults to <dataset-root>/Clips.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        type=Path,
        help=(
            "Box of Lies manifest path. Defaults to "
            f"<dataset-root>/{DEFAULT_BOXOFLIES_MANIFEST_NAME}."
        ),
    )
    parser.add_argument(
        "--playlist-url",
        default=DEFAULT_BOXOFLIES_PLAYLIST_URL,
        help="YouTube playlist URL containing the full Box of Lies source videos.",
    )
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="Rebuild the manifest from annotations and the playlist even if it already exists.",
    )
    parser.add_argument(
        "--workers",
        default=4,
        type=int,
        help="Parallel workers used while cutting clips.",
    )
    parser.add_argument("--yt-dlp", default=None, help="yt-dlp executable; auto-detected by default.")
    parser.add_argument("--ffmpeg", default=None, help="ffmpeg executable; auto-detected by default.")
    parser.add_argument("--ffprobe", default=None, help="ffprobe executable; auto-detected by default.")
    parser.add_argument("--source-format", default=DEFAULT_SOURCE_FORMAT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite-videos", action="store_true")
    parser.add_argument("--overwrite-clips", action="store_true")
    parser.add_argument("--fail-on-error", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        help="Only process the first N selected utterance clips.",
    )
    parser.add_argument(
        "--only-video-id",
        action="append",
        default=[],
        help="Only process the selected Box of Lies utterance video_id.",
    )
    parser.add_argument(
        "--only-yt-id",
        action="append",
        default=[],
        help="Only process segments from the selected YouTube video ID.",
    )
    parser.add_argument("--retries", type=int, default=10)
    parser.add_argument("--fragment-retries", type=int, default=10)
    parser.add_argument("--sleep-requests", type=float, default=0.0)
    parser.add_argument("--sleep-interval", type=float, default=0.0)
    parser.add_argument("--max-sleep-interval", type=float, default=0.0)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--crf", default="18")
    parser.add_argument("--audio-bitrate", default="128k")
    parser.add_argument("--duration-tolerance", type=float, default=0.5)


def run_download(args: argparse.Namespace) -> int:
    resolve_runtime_paths(args)
    args.ffmpeg, args.ffprobe, ffmpeg_note = prefer_system_ffmpeg(
        args.ffmpeg,
        args.ffprobe,
        ffmpeg_explicit=args.ffmpeg_explicit,
        ffprobe_explicit=args.ffprobe_explicit,
    )
    normalize_overwrite_args(args)
    if args.workers < 1:
        print("--workers must be at least 1", file=sys.stderr)
        return 2

    try:
        manifest_segments = ensure_manifest_segments(args)
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1

    selected_segments = select_segments(
        manifest_segments,
        only_video_ids=set(args.only_video_id),
        only_yt_ids=set(args.only_yt_id),
        limit=args.limit,
    )
    selected_source_ids = sorted(
        {
            segment.source_youtube_id
            for segment in selected_segments
            if segment.source_youtube_id is not None
        }
    )

    print(f"mode {args.mode}")
    print(f"dataset_root {args.dataset_root}")
    print(f"manifest {args.manifest}")
    print(f"yt_dlp {' '.join(args.yt_dlp)}")
    if ffmpeg_note:
        print(ffmpeg_note)
    print(f"ffmpeg {args.ffmpeg}")
    print(f"ffprobe {args.ffprobe}")
    print(f"segments_total {len(manifest_segments)}")
    print(f"segments_selected {len(selected_segments)}")
    print(f"source_videos_selected {len(selected_source_ids)}")

    if args.dry_run:
        print("dry_run true")
        return 0

    source_results: list[SourceDownloadResult] = []
    if args.mode in {"all", "videos"}:
        for index, yt_id in enumerate(selected_source_ids, start=1):
            result = download_youtube_video(
                yt_id=yt_id,
                source_dir=args.source_dir,
                yt_dlp=args.yt_dlp,
                ffprobe=args.ffprobe,
                source_format=args.source_format,
                overwrite=args.overwrite_videos,
                retries=args.retries,
                fragment_retries=args.fragment_retries,
                sleep_requests=args.sleep_requests,
                sleep_interval=args.sleep_interval,
                max_sleep_interval=args.max_sleep_interval,
            )
            source_results.append(result)
            print(
                f"{index}/{len(selected_source_ids)} source {result.status} {yt_id}: {result.message}",
                flush=True,
            )
        print_counter("Source summary:", (result.status for result in source_results))

    clip_results: list[ClipResult] = []
    if args.mode in {"all", "clips"} and selected_segments:
        completed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(cut_segment_clip, args, segment): segment
                for segment in selected_segments
            }
            for future in as_completed(futures):
                completed += 1
                result = future.result()
                clip_results.append(result)
                print(
                    f"{completed}/{len(selected_segments)} clip {result.status} "
                    f"{result.video_id}: {result.message}",
                    flush=True,
                )
        print_counter("Clip summary:", (result.status for result in clip_results))

    source_has_errors = any(
        result.status in {"error_youtube", "error_validate"} for result in source_results
    )
    clip_has_errors = any(
        result.status in {"error_manifest", "error_source_video", "error_ffmpeg"}
        for result in clip_results
    )
    if args.fail_on_error and (source_has_errors or clip_has_errors):
        return 1
    return 0
