"""Video frame extraction helpers (lazy-loading OpenCV)."""

from __future__ import annotations

import shutil
from pathlib import Path

from core.schema import IMAGE_EXTENSIONS


def count_frame_files(frame_dir: Path) -> int:
    if not frame_dir.is_dir():
        return 0
    return sum(
        1
        for item in frame_dir.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def write_n_frames(frame_dir: Path, frame_count: int) -> None:
    (frame_dir / "n_frames").write_text(str(frame_count), encoding="utf-8")


def read_frame_count(frame_dir: Path) -> int | None:
    n_frames_path = frame_dir / "n_frames"
    if n_frames_path.is_file():
        return int(n_frames_path.read_text(encoding="utf-8").strip())
    if not frame_dir.is_dir():
        return None
    count = count_frame_files(frame_dir)
    return count if count > 0 else None


def extract_frames(
    video_path: Path,
    frame_dir: Path,
    overwrite: bool,
) -> tuple[int, bool]:
    if frame_dir.exists() and overwrite:
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    existing_count = count_frame_files(frame_dir)
    if existing_count > 0 and not overwrite:
        write_n_frames(frame_dir, existing_count)
        return existing_count, True

    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video for frame extraction: {video_path}")

    frame_count = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_count += 1
            output_path = frame_dir / f"{frame_count:06d}.jpg"
            if not cv2.imwrite(str(output_path), frame):
                raise RuntimeError(f"Could not write extracted frame: {output_path}")
    finally:
        capture.release()

    if frame_count == 0:
        raise RuntimeError(f"No frames were extracted from video: {video_path}")
    write_n_frames(frame_dir, frame_count)
    return frame_count, False
