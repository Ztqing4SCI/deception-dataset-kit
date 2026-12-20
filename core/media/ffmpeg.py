"""Shared yt-dlp, ffmpeg, and ffprobe utilities for dataset downloaders."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


DEFAULT_SOURCE_FORMAT = "18/best[ext=mp4][vcodec!=none][acodec!=none]/best[ext=mp4]"


@dataclass(frozen=True)
class MediaValidation:
    ok: bool
    duration: float
    size: int
    message: str
    width: int = 0
    height: int = 0


@dataclass(frozen=True)
class SourceDownloadResult:
    yt_id: str
    status: str
    output_file: str
    duration: str
    size: str
    message: str


class DirectUrlCache:
    """Thread-safe cache of direct media URLs resolved via yt-dlp."""

    def __init__(self, yt_dlp: list[str], ydl_format: str) -> None:
        self.yt_dlp = yt_dlp
        self.ydl_format = ydl_format
        self._urls: dict[str, str] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.Lock()

    def get(self, yt_id: str) -> str:
        with self._lock:
            if yt_id in self._urls:
                return self._urls[yt_id]
            if yt_id in self._errors:
                raise RuntimeError(self._errors[yt_id])

            url = f"https://www.youtube.com/watch?v={yt_id}"
            command = [
                *self.yt_dlp,
                "--no-update",
                "--no-playlist",
                "--no-warnings",
                "-f",
                self.ydl_format,
                "--get-url",
                url,
            ]
            proc = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc.returncode != 0:
                message = compact_message(proc.stderr or proc.stdout)
                self._errors[yt_id] = message
                raise RuntimeError(message)

            urls = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            if not urls:
                message = "yt-dlp returned no direct media URL"
                self._errors[yt_id] = message
                raise RuntimeError(message)
            if len(urls) > 1:
                message = "selected clip format returned multiple URLs; choose a combined format"
                self._errors[yt_id] = message
                raise RuntimeError(message)

            self._urls[yt_id] = urls[0]
            return urls[0]


def compact_message(message: object, limit: int = 500) -> str:
    text = " ".join(str(message).split())
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def missing_command_message(command: list[str], hint: str | None = None) -> str:
    command_text = " ".join(command)
    message = f"Required command is unavailable: {command_text}."
    if hint:
        message += f" {hint}"
    return message


def resolve_executable(name: str, explicit: str | None) -> str:
    if explicit:
        return str(Path(explicit).expanduser())

    found = shutil.which(name)
    if found:
        return found

    sibling = Path(sys.executable).with_name(name)
    if sibling.exists():
        return str(sibling)

    return name


def resolve_yt_dlp(explicit: str | None) -> list[str]:
    if explicit:
        return [str(Path(explicit).expanduser())]

    executable = resolve_executable("yt-dlp", None)
    if executable != "yt-dlp":
        return [executable]

    module_check = subprocess.run(
        [sys.executable, "-m", "yt_dlp", "--version"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if module_check.returncode == 0:
        return [sys.executable, "-m", "yt_dlp"]

    return ["yt-dlp"]


def ffmpeg_encoder_names(ffmpeg: str) -> set[str]:
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        return set()
    if proc.returncode != 0:
        return set()

    encoders: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and "." in parts[0]:
            encoders.add(parts[1])
    return encoders


def prefer_system_ffmpeg(
    ffmpeg: str,
    ffprobe: str,
    ffmpeg_explicit: bool,
    ffprobe_explicit: bool,
) -> tuple[str, str, str | None]:
    if ffmpeg_explicit:
        return ffmpeg, ffprobe, None
    if "libx264" in ffmpeg_encoder_names(ffmpeg):
        return ffmpeg, ffprobe, None

    system_ffmpeg = Path("/usr/bin/ffmpeg")
    system_ffprobe = Path("/usr/bin/ffprobe")
    if not system_ffmpeg.is_file():
        return ffmpeg, ffprobe, None
    if "libx264" not in ffmpeg_encoder_names(str(system_ffmpeg)):
        return ffmpeg, ffprobe, None

    chosen_ffprobe = ffprobe
    if not ffprobe_explicit and system_ffprobe.is_file():
        chosen_ffprobe = str(system_ffprobe)
    return (
        str(system_ffmpeg),
        chosen_ffprobe,
        (
            f"Resolved ffmpeg {ffmpeg} does not provide libx264; "
            f"using {system_ffmpeg} instead."
        ),
    )


def normalize_overwrite_args(args: argparse.Namespace) -> None:
    if args.overwrite:
        args.overwrite_videos = True
        args.overwrite_clips = True


def print_counter(title: str, statuses: Iterable[str]) -> None:
    counts = Counter(statuses)
    print(title)
    for status, count in sorted(counts.items()):
        print(f"  {status}: {count}")


def validate_media(
    ffprobe: str,
    path: Path,
    expected_duration: float | None = None,
    duration_tolerance: float = 0.5,
    expected_dimensions: tuple[int, int] | None = None,
) -> MediaValidation:
    if not path.exists():
        return MediaValidation(False, 0.0, 0, "file does not exist")
    if path.stat().st_size < 1024:
        return MediaValidation(False, 0.0, path.stat().st_size, "file is too small")

    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration,size:stream=codec_type,width,height",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        return MediaValidation(
            False,
            0.0,
            0,
            missing_command_message(
                command,
                hint="Install ffprobe or pass --ffprobe /path/to/ffprobe.",
            ),
        )
    if proc.returncode != 0:
        return MediaValidation(False, 0.0, 0, f"ffprobe failed: {compact_message(proc.stderr)}")

    try:
        info = json.loads(proc.stdout)
        duration = float(info.get("format", {}).get("duration", 0.0))
        size = int(info.get("format", {}).get("size", 0))
        video_streams = [
            stream for stream in info.get("streams", []) if stream.get("codec_type") == "video"
        ]
        has_video = bool(video_streams)
        width = int(video_streams[0].get("width", 0)) if video_streams else 0
        height = int(video_streams[0].get("height", 0)) if video_streams else 0
    except Exception as exc:
        return MediaValidation(False, 0.0, 0, f"ffprobe parse failed: {compact_message(exc)}")

    if not has_video:
        return MediaValidation(False, duration, size, "output file has no video stream")
    if duration <= 0 or size <= 0:
        return MediaValidation(
            False, duration, size, f"invalid media duration={duration:.3f} size={size}"
        )
    if expected_duration is not None and abs(duration - expected_duration) > duration_tolerance:
        return MediaValidation(
            False,
            duration,
            size,
            f"duration mismatch: actual={duration:.3f} expected={expected_duration:.3f}",
        )
    if expected_dimensions is not None and (width, height) != expected_dimensions:
        expected_width, expected_height = expected_dimensions
        return MediaValidation(
            False,
            duration,
            size,
            f"dimension mismatch: actual={width}x{height} expected={expected_width}x{expected_height}",
            width,
            height,
        )
    return MediaValidation(True, duration, size, "ok", width, height)


def download_youtube_video(
    *,
    yt_id: str,
    source_dir: Path,
    yt_dlp: list[str],
    ffprobe: str,
    source_format: str,
    overwrite: bool,
    retries: int = 10,
    fragment_retries: int = 10,
    sleep_requests: float = 0.0,
    sleep_interval: float = 0.0,
    max_sleep_interval: float = 0.0,
) -> SourceDownloadResult:
    output_file = source_dir / f"{yt_id}.mp4"
    source_dir.mkdir(parents=True, exist_ok=True)

    existing = validate_media(ffprobe, output_file)
    if existing.ok and not overwrite:
        return SourceDownloadResult(
            yt_id=yt_id,
            status="skipped_existing",
            output_file=str(output_file),
            duration=f"{existing.duration:.3f}",
            size=str(existing.size),
            message="source video already exists",
        )

    command = [*yt_dlp]
    if overwrite or output_file.exists():
        command.append("--force-overwrites")
    command.extend(
        [
            "--no-update",
            "--no-playlist",
            "--continue",
            "--retries",
            str(retries),
            "--fragment-retries",
            str(fragment_retries),
            "-f",
            source_format,
            "--merge-output-format",
            "mp4",
            "-o",
            str(source_dir / f"{yt_id}.%(ext)s"),
            f"https://www.youtube.com/watch?v={yt_id}",
        ]
    )
    if sleep_requests:
        command.extend(["--sleep-requests", str(sleep_requests)])
    if sleep_interval:
        command.extend(["--sleep-interval", str(sleep_interval)])
    if max_sleep_interval:
        command.extend(["--max-sleep-interval", str(max_sleep_interval)])

    try:
        proc = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except FileNotFoundError:
        return SourceDownloadResult(
            yt_id=yt_id,
            status="error_youtube",
            output_file=str(output_file),
            duration="",
            size="",
            message=missing_command_message(
                command,
                hint="Install yt-dlp in the current environment or pass --yt-dlp /path/to/yt-dlp.",
            ),
        )
    if proc.returncode != 0:
        return SourceDownloadResult(
            yt_id=yt_id,
            status="error_youtube",
            output_file=str(output_file),
            duration="",
            size="",
            message=compact_message(proc.stdout),
        )

    validation = validate_media(ffprobe, output_file)
    if not validation.ok:
        return SourceDownloadResult(
            yt_id=yt_id,
            status="error_validate",
            output_file=str(output_file),
            duration=f"{validation.duration:.3f}" if validation.duration else "",
            size=str(validation.size) if validation.size else "",
            message=validation.message,
        )

    return SourceDownloadResult(
        yt_id=yt_id,
        status="downloaded",
        output_file=str(output_file),
        duration=f"{validation.duration:.3f}",
        size=str(validation.size),
        message="ok",
    )


def run_ffmpeg_clip_attempt(
    *,
    ffmpeg: str,
    ffprobe: str,
    input_value: str,
    start_seconds: float,
    duration_seconds: float,
    tmp_path: Path,
    accurate_seek: bool,
    preset: str = "veryfast",
    crf: str = "18",
    audio_bitrate: str = "128k",
    duration_tolerance: float = 0.5,
    video_filter: str | None = None,
    expected_dimensions: tuple[int, int] | None = None,
) -> tuple[bool, str]:
    if tmp_path.exists():
        tmp_path.unlink()

    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    if not accurate_seek:
        command.extend(["-ss", f"{start_seconds:.3f}"])
    command.extend(["-i", input_value])
    if accurate_seek:
        command.extend(["-ss", f"{start_seconds:.3f}"])
    if video_filter:
        command.extend(["-vf", video_filter])
    command.extend(
        [
            "-t",
            f"{duration_seconds:.3f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-r",
            "25",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            audio_bitrate,
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(tmp_path),
        ]
    )

    try:
        proc = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        if tmp_path.exists():
            tmp_path.unlink()
        return False, missing_command_message(
            command,
            hint="Install ffmpeg or pass --ffmpeg /path/to/ffmpeg.",
        )
    if proc.returncode != 0:
        if tmp_path.exists():
            tmp_path.unlink()
        return False, compact_message(proc.stderr or proc.stdout)

    validation = validate_media(
        ffprobe,
        tmp_path,
        expected_duration=duration_seconds,
        duration_tolerance=duration_tolerance,
        expected_dimensions=expected_dimensions,
    )
    if not validation.ok:
        if tmp_path.exists():
            tmp_path.unlink()
        return False, validation.message
    return True, "ok"


def cut_clip_with_ffmpeg(
    *,
    ffmpeg: str,
    ffprobe: str,
    input_value: str,
    output_path: Path,
    start_seconds: float,
    duration_seconds: float,
    overwrite: bool,
    preset: str = "veryfast",
    crf: str = "18",
    audio_bitrate: str = "128k",
    duration_tolerance: float = 0.5,
    video_filter: str | None = None,
    expected_dimensions: tuple[int, int] | None = None,
    existing_message: str = "clip already exists",
) -> tuple[str, str]:
    """Cut a clip with fast-seek + accurate-seek fallback. Returns (status, message)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = validate_media(
        ffprobe,
        output_path,
        expected_duration=duration_seconds,
        duration_tolerance=duration_tolerance,
        expected_dimensions=expected_dimensions,
    )
    if existing.ok and not overwrite:
        return "skipped_existing", existing_message

    tmp_path = output_path.with_name(f"{output_path.name}.part.{os.getpid()}")
    valid, message = run_ffmpeg_clip_attempt(
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        input_value=input_value,
        start_seconds=start_seconds,
        duration_seconds=duration_seconds,
        tmp_path=tmp_path,
        accurate_seek=False,
        preset=preset,
        crf=crf,
        audio_bitrate=audio_bitrate,
        duration_tolerance=duration_tolerance,
        video_filter=video_filter,
        expected_dimensions=expected_dimensions,
    )
    if not valid:
        first_message = message
        valid, message = run_ffmpeg_clip_attempt(
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            input_value=input_value,
            start_seconds=start_seconds,
            duration_seconds=duration_seconds,
            tmp_path=tmp_path,
            accurate_seek=True,
            preset=preset,
            crf=crf,
            audio_bitrate=audio_bitrate,
            duration_tolerance=duration_tolerance,
            video_filter=video_filter,
            expected_dimensions=expected_dimensions,
        )
        if valid:
            message = f"ok after accurate seek fallback; fast seek failed: {first_message}"

    if not valid:
        return "error_ffmpeg", message

    tmp_path.replace(output_path)
    return "downloaded", message
