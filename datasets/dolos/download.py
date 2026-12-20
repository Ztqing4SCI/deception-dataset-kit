"""Download and cut DOLOS source media."""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from core.media.ffmpeg import (
    DEFAULT_SOURCE_FORMAT,
    DirectUrlCache,
    SourceDownloadResult,
    compact_message,
    cut_clip_with_ffmpeg,
    download_youtube_video,
    normalize_overwrite_args,
    prefer_system_ffmpeg,
    print_counter,
    resolve_executable,
    resolve_yt_dlp,
    validate_media,
)


REQUIRED_COLUMNS = ("YT_Video_ID", "file_name", "start_time", "end_time", "label")
CLIP_REPORT_FIELDNAMES = [
    "csv_line",
    "yt_id",
    "file_name",
    "output_file",
    "start_seconds",
    "end_seconds",
    "duration",
    "label",
    "duplicate_of_line",
    "status",
    "message",
]
SOURCE_REPORT_FIELDNAMES = ["yt_id", "status", "output_file", "duration", "size", "message"]
BAD_STATUSES = {"invalid_time", "error_youtube", "error_ffmpeg", "error_source_video"}
SOURCE_BAD_STATUSES = {"error_youtube", "error_validate"}
DEFAULT_CLIP_FORMAT = "22/18/best[ext=mp4][vcodec!=none][acodec!=none]/best[ext=mp4]/best"
LS_WILTY_EP8_PREFIX = "LS_WILTY_EP8"
LS_WILTY_EP8_CROP_FILTER = "crop=470:264:5:48,scale=640:360,setsar=1"
LS_WILTY_EP8_OUTPUT_SIZE = (640, 360)


@dataclass(frozen=True)
class Clip:
    csv_line: int
    yt_id: str
    file_name: str
    output_name: str
    label: str
    start_seconds: float
    end_seconds: float
    out_path: Path
    duplicate_of_line: int | None = None

    @property
    def duration(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class ClipResult:
    csv_line: int
    yt_id: str
    file_name: str
    output_file: str
    start_seconds: str
    end_seconds: str
    duration: str
    label: str
    duplicate_of_line: str
    status: str
    message: str


def default_dolos_dir() -> Path:
    cwd = Path.cwd()
    candidates = [cwd / "DOLOS", cwd / "Datasets" / "DOLOS"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_path(explicit: Path | None, default: Path) -> Path:
    return explicit.expanduser() if explicit is not None else default


def resolve_runtime_paths(args: argparse.Namespace) -> None:
    args.ffmpeg_explicit = args.ffmpeg is not None
    args.ffprobe_explicit = args.ffprobe is not None
    args.dolos_dir = args.dolos_dir.expanduser() if args.dolos_dir else default_dolos_dir()
    args.csv = resolve_path(args.csv, args.dolos_dir / "dolos_timestamps.csv")
    args.source_dir = resolve_path(args.source_dir, args.dolos_dir / "videos")
    args.out_dir = resolve_path(args.out_dir, args.dolos_dir / "clips")
    args.report = resolve_path(args.report, args.dolos_dir / "download_report.csv")
    args.source_report = resolve_path(
        args.source_report, args.dolos_dir / "full_video_download_report.csv"
    )
    args.bad_file = resolve_path(args.bad_file, args.dolos_dir / "bad_files_videos.txt")
    args.yt_dlp = resolve_yt_dlp(args.yt_dlp)
    args.ffmpeg = resolve_executable("ffmpeg", args.ffmpeg)
    args.ffprobe = resolve_executable("ffprobe", args.ffprobe)


def parse_time(value: str, paired_value: str) -> float:
    value = value.strip()
    paired_has_clock = ":" in paired_value

    if not value:
        raise ValueError("empty timestamp")

    sign = -1 if value.startswith("-") else 1
    if value.startswith(("-", "+")):
        value = value[1:].strip()
        if not value:
            raise ValueError("empty timestamp")

    if ":" not in value:
        number = float(value)
        seconds = number * 60 if paired_has_clock else number
        return sign * seconds

    parts = [part.strip() for part in value.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return sign * (int(minutes) * 60 + float(seconds))
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return sign * (int(hours) * 3600 + int(minutes) * 60 + float(seconds))

    raise ValueError(f"unsupported timestamp format: {value!r}")


def parse_replacements(values: list[str]) -> dict[str, str]:
    replacements: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid --replace-yt-id value {value!r}; expected OLD=NEW")
        old, new = [part.strip() for part in value.split("=", 1)]
        if not old or not new:
            raise ValueError(f"invalid --replace-yt-id value {value!r}; expected OLD=NEW")
        replacements[old] = new
    return replacements


def parse_time_offsets(values: list[str]) -> dict[str, float]:
    offsets: dict[str, float] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid --time-offset value {value!r}; expected YT_ID=OFFSET")
        key, raw_offset = [part.strip() for part in value.split("=", 1)]
        if not key or not raw_offset:
            raise ValueError(f"invalid --time-offset value {value!r}; expected YT_ID=OFFSET")
        offsets[key] = parse_time(raw_offset, "")
    return offsets


def parse_line_filter(value: str | None) -> set[int] | None:
    if not value:
        return None
    lines: set[int] = set()
    for chunk in value.split(","):
        chunk = chunk.strip()
        if chunk:
            lines.add(int(chunk))
    return lines


def load_clips(
    csv_path: Path,
    out_dir: Path,
    replacements: dict[str, str] | None = None,
    time_offsets: dict[str, float] | None = None,
) -> tuple[list[Clip], list[ClipResult], int, int]:
    clips: list[Clip] = []
    errors: list[ClipResult] = []
    seen_file_names: dict[str, int] = {}
    all_file_names: list[str] = []
    all_yt_ids: set[str] = set()
    replacements = replacements or {}
    time_offsets = time_offsets or {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        missing = [column for column in REQUIRED_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"missing required column(s): {', '.join(missing)}")

        for csv_line, row in enumerate(reader, start=2):
            original_yt_id = row["YT_Video_ID"].strip()
            yt_id = replacements.get(original_yt_id, original_yt_id)
            file_name = row["file_name"].strip()
            label = row["label"].strip()
            start_raw = row["start_time"].strip()
            end_raw = row["end_time"].strip()

            all_file_names.append(file_name)
            all_yt_ids.add(yt_id)

            try:
                start_seconds = parse_time(start_raw, end_raw)
                end_seconds = parse_time(end_raw, start_raw)
                offset_seconds = time_offsets.get(
                    original_yt_id, time_offsets.get(yt_id, 0.0)
                )
                start_seconds += offset_seconds
                end_seconds += offset_seconds
                if end_seconds <= start_seconds:
                    raise ValueError(
                        f"end_time must be greater than start_time ({start_raw} -> {end_raw})"
                    )
            except Exception as exc:
                errors.append(
                    ClipResult(
                        csv_line=csv_line,
                        yt_id=yt_id,
                        file_name=file_name,
                        output_file="",
                        start_seconds="",
                        end_seconds="",
                        duration="",
                        label=label,
                        duplicate_of_line="",
                        status="invalid_time",
                        message=compact_message(exc),
                    )
                )
                continue

            duplicate_of_line = seen_file_names.get(file_name)
            output_name = file_name if duplicate_of_line is None else f"{file_name}__row{csv_line}"
            if duplicate_of_line is None:
                seen_file_names[file_name] = csv_line

            clips.append(
                Clip(
                    csv_line=csv_line,
                    yt_id=yt_id,
                    file_name=file_name,
                    output_name=output_name,
                    label=label,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    out_path=out_dir / f"{output_name}.mp4",
                    duplicate_of_line=duplicate_of_line,
                )
            )

    return clips, errors, len(all_yt_ids), len(set(all_file_names))


def select_clips(
    clips: Iterable[Clip],
    only_lines: set[int] | None,
    only_ids: set[str],
    limit: int | None,
) -> list[Clip]:
    selected = [
        clip
        for clip in clips
        if (only_lines is None or clip.csv_line in only_lines)
        and (not only_ids or clip.yt_id in only_ids)
    ]
    if limit is not None:
        selected = selected[:limit]
    return selected


def select_parse_errors(
    errors: Iterable[ClipResult],
    only_lines: set[int] | None,
    only_ids: set[str],
) -> list[ClipResult]:
    return [
        error
        for error in errors
        if (only_lines is None or error.csv_line in only_lines)
        and (not only_ids or error.yt_id in only_ids)
    ]


def unique_source_ids(clips: Iterable[Clip], errors: Iterable[ClipResult]) -> list[str]:
    ids = {clip.yt_id for clip in clips}
    ids.update(error.yt_id for error in errors if error.yt_id)
    return sorted(ids)


def clip_to_result(clip: Clip, status: str, message: object) -> ClipResult:
    return ClipResult(
        csv_line=clip.csv_line,
        yt_id=clip.yt_id,
        file_name=clip.file_name,
        output_file=str(clip.out_path),
        start_seconds=f"{clip.start_seconds:.3f}",
        end_seconds=f"{clip.end_seconds:.3f}",
        duration=f"{clip.duration:.3f}",
        label=clip.label,
        duplicate_of_line="" if clip.duplicate_of_line is None else str(clip.duplicate_of_line),
        status=status,
        message=compact_message(message),
    )


def clip_video_filter(args: argparse.Namespace, clip: Clip) -> str | None:
    if args.crop_ls_wilty_ep8 and clip.file_name.startswith(LS_WILTY_EP8_PREFIX):
        return LS_WILTY_EP8_CROP_FILTER
    return None


def expected_clip_dimensions(args: argparse.Namespace, clip: Clip) -> tuple[int, int] | None:
    if clip_video_filter(args, clip):
        return LS_WILTY_EP8_OUTPUT_SIZE
    return None


def cut_clip_from_input(
    args: argparse.Namespace,
    clip: Clip,
    input_value: str,
    source_label: str,
) -> ClipResult:
    video_filter = clip_video_filter(args, clip)
    status, message = cut_clip_with_ffmpeg(
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        input_value=input_value,
        output_path=clip.out_path,
        start_seconds=clip.start_seconds,
        duration_seconds=clip.duration,
        overwrite=args.overwrite_clips,
        preset=args.preset,
        crf=args.crf,
        audio_bitrate=args.audio_bitrate,
        duration_tolerance=args.duration_tolerance,
        video_filter=video_filter,
        expected_dimensions=expected_clip_dimensions(args, clip),
        existing_message="output file already exists",
    )
    if status != "downloaded":
        return clip_to_result(clip, status, message)

    suffix = f"; {message}" if message != "ok" else ""
    crop_suffix = f"; vf={video_filter}" if video_filter else ""
    return clip_to_result(
        clip,
        "downloaded",
        f"ok; source={source_label}{crop_suffix}{suffix}",
    )


def cut_clip_from_local_source(args: argparse.Namespace, clip: Clip) -> ClipResult:
    source_file = args.source_dir / f"{clip.yt_id}.mp4"
    validation = validate_media(args.ffprobe, source_file)
    if not validation.ok:
        return clip_to_result(
            clip,
            "error_source_video",
            f"source video unavailable: {source_file}; {validation.message}",
        )
    return cut_clip_from_input(
        args,
        clip,
        input_value=str(source_file),
        source_label="local_full_video",
    )


def download_clip_direct(
    args: argparse.Namespace,
    clip: Clip,
    url_cache: DirectUrlCache,
) -> ClipResult:
    try:
        direct_url = url_cache.get(clip.yt_id)
    except Exception as exc:
        return clip_to_result(clip, "error_youtube", exc)
    return cut_clip_from_input(
        args,
        clip,
        input_value=direct_url,
        source_label="youtube_direct_url",
    )


def write_clip_report(results: list[ClipResult], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8", newline="") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=CLIP_REPORT_FIELDNAMES)
        writer.writeheader()
        for result in sorted(results, key=lambda item: item.csv_line):
            writer.writerow(result.__dict__)


def write_source_report(results: list[SourceDownloadResult], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8", newline="") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=SOURCE_REPORT_FIELDNAMES)
        writer.writeheader()
        for result in sorted(results, key=lambda item: item.yt_id):
            writer.writerow(result.__dict__)


def write_bad_file(results: list[ClipResult], bad_file_path: Path) -> None:
    bad_file_path.parent.mkdir(parents=True, exist_ok=True)
    with bad_file_path.open("w", encoding="utf-8") as bad_file:
        for result in sorted(results, key=lambda item: item.csv_line):
            if result.status in BAD_STATUSES:
                bad_file.write(
                    f"{result.csv_line},{result.yt_id},{result.file_name},"
                    f"{result.status},{result.message}\n"
                )


def source_dry_run_summary(args: argparse.Namespace, source_ids: list[str]) -> None:
    existing = 0
    invalid = 0
    missing: list[str] = []
    for yt_id in source_ids:
        path = args.source_dir / f"{yt_id}.mp4"
        validation = validate_media(args.ffprobe, path)
        if validation.ok:
            existing += 1
        elif path.exists():
            invalid += 1
            missing.append(yt_id)
        else:
            missing.append(yt_id)
    print(f"selected_source_videos {len(source_ids)}")
    print(f"existing_source_videos {existing}")
    print(f"invalid_source_videos {invalid}")
    print(f"missing_source_videos {len(missing)}")
    for yt_id in missing:
        print(f"missing {yt_id}")


def download_sources(args: argparse.Namespace, source_ids: list[str]) -> list[SourceDownloadResult]:
    results: list[SourceDownloadResult] = []
    for index, yt_id in enumerate(source_ids, start=1):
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
        results.append(result)
        write_source_report(results, args.source_report)
        print(f"{index}/{len(source_ids)} source {result.status} {yt_id}: {result.message}", flush=True)
    return results


def process_clips(
    args: argparse.Namespace,
    clips: list[Clip],
    parse_errors: list[ClipResult],
    source_results: dict[str, SourceDownloadResult] | None,
) -> list[ClipResult]:
    results: list[ClipResult] = list(parse_errors)
    if not clips:
        return results

    url_cache = DirectUrlCache(args.yt_dlp, args.clip_format) if args.mode == "clips" else None

    def run_one(clip: Clip) -> ClipResult:
        if args.mode == "clips":
            assert url_cache is not None
            return download_clip_direct(args, clip, url_cache)

        if source_results is not None:
            source_result = source_results.get(clip.yt_id)
            if source_result and source_result.status in SOURCE_BAD_STATUSES:
                return clip_to_result(
                    clip,
                    "error_source_video",
                    f"source video unavailable: {source_result.status}; {source_result.message}",
                )
        return cut_clip_from_local_source(args, clip)

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_one, clip): clip for clip in clips}
        for future in as_completed(futures):
            completed += 1
            result = future.result()
            results.append(result)
            print(
                f"{completed}/{len(clips)} clip {result.status} "
                f"line {result.csv_line} {result.file_name}: {result.message}",
                flush=True,
            )

    return results


def add_download_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=("all", "videos", "clips"), default="all")
    parser.add_argument(
        "--dolos-dir",
        default=None,
        type=Path,
        help="DOLOS data directory. Defaults to ./DOLOS or ./Datasets/DOLOS.",
    )
    parser.add_argument("--csv", default=None, type=Path)
    parser.add_argument("--source-dir", default=None, type=Path)
    parser.add_argument("--out-dir", default=None, type=Path)
    parser.add_argument("--workers", default=5, type=int)
    parser.add_argument("--yt-dlp", default=None, help="yt-dlp executable; auto-detected by default.")
    parser.add_argument("--ffmpeg", default=None, help="ffmpeg executable; auto-detected by default.")
    parser.add_argument("--ffprobe", default=None, help="ffprobe executable; auto-detected by default.")
    parser.add_argument("--source-format", default=DEFAULT_SOURCE_FORMAT)
    parser.add_argument("--clip-format", default=DEFAULT_CLIP_FORMAT)
    parser.add_argument("--format", dest="clip_format", help=argparse.SUPPRESS)
    parser.add_argument("--report", default=None, type=Path)
    parser.add_argument("--source-report", default=None, type=Path)
    parser.add_argument("--bad-file", default=None, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--crop-ls-wilty-ep8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply the known LS_WILTY_EP8 crop/scale filter while cutting clips.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite-videos", action="store_true")
    parser.add_argument("--overwrite-clips", action="store_true")
    parser.add_argument("--fail-on-error", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        help="Select only the first N matching clips, or first N source videos in videos mode.",
    )
    parser.add_argument("--only-lines", help="Comma-separated CSV line numbers to select.")
    parser.add_argument("--only-id", action="append", default=[], help="Select a YouTube ID.")
    parser.add_argument(
        "--replace-yt-id",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="Use NEW YouTube ID for rows whose CSV YT_Video_ID is OLD.",
    )
    parser.add_argument(
        "--time-offset",
        action="append",
        default=[],
        metavar="YT_ID=OFFSET",
        help="Add OFFSET to timestamps for rows with this original or replacement YouTube ID.",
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
        replacements = parse_replacements(args.replace_yt_id)
        time_offsets = parse_time_offsets(args.time_offset)
        only_lines = parse_line_filter(args.only_lines)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    only_ids = set(args.only_id)
    clips, parse_errors, unique_yt_ids, unique_file_names = load_clips(
        args.csv,
        args.out_dir,
        replacements=replacements,
        time_offsets=time_offsets,
    )
    duplicate_count = sum(1 for clip in clips if clip.duplicate_of_line is not None)
    clip_limit = None if args.mode == "videos" else args.limit
    selected_clips = select_clips(clips, only_lines, only_ids, clip_limit)
    selected_parse_errors = select_parse_errors(parse_errors, only_lines, only_ids)
    source_ids = unique_source_ids(selected_clips, selected_parse_errors)
    if args.mode == "videos" and args.limit is not None:
        source_ids = source_ids[: args.limit]

    print(f"mode {args.mode}")
    print(f"dolos_dir {args.dolos_dir}")
    print(f"yt_dlp {' '.join(args.yt_dlp)}")
    if ffmpeg_note:
        print(ffmpeg_note)
    print(f"ffmpeg {args.ffmpeg}")
    print(f"ffprobe {args.ffprobe}")
    print(f"CSV rows: {len(clips) + len(parse_errors)}")
    print(f"Valid clips: {len(clips)}")
    print(f"Unique YouTube IDs: {unique_yt_ids}")
    print(f"Unique file names: {unique_file_names}")
    print(f"Duplicate file names: {duplicate_count}")
    print(f"Selected clips: {len(selected_clips)}")

    if selected_parse_errors:
        print(f"Invalid selected rows: {len(selected_parse_errors)}")
        for result in selected_parse_errors[:10]:
            print(f"  line {result.csv_line}: {result.file_name}: {result.message}")

    if args.mode in {"all", "videos"}:
        source_dry_run_summary(args, source_ids)

    if args.dry_run:
        print("dry_run true")
        return 1 if args.fail_on_error and selected_parse_errors else 0

    source_results: list[SourceDownloadResult] = []
    if args.mode in {"all", "videos"}:
        source_results = download_sources(args, source_ids)
        print_counter("Source summary:", (result.status for result in source_results))

    clip_results: list[ClipResult] = []
    if args.mode in {"all", "clips"}:
        source_by_id = {result.yt_id: result for result in source_results} if source_results else None
        clip_results = process_clips(args, selected_clips, selected_parse_errors, source_by_id)
        write_clip_report(clip_results, args.report)
        write_bad_file(clip_results, args.bad_file)
        print_counter("Clip summary:", (result.status for result in clip_results))
        print(f"Report: {args.report}")
        print(f"Bad files: {args.bad_file}")

    if args.mode in {"all", "videos"}:
        print(f"Source report: {args.source_report}")

    source_has_errors = any(result.status in SOURCE_BAD_STATUSES for result in source_results)
    clip_has_errors = any(result.status in BAD_STATUSES for result in clip_results)
    if args.fail_on_error and (source_has_errors or clip_has_errors):
        return 1
    return 0
