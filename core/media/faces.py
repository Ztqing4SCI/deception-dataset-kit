"""MTCNN-aligned face frame extraction helpers (lazy-loading OpenCV and TFLite)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from core.media.frames import count_frame_files, write_n_frames


FACE_IMAGE_SIZE = 224


class MtcnnFaceCropper:
    def __init__(self, output_size: int = FACE_IMAGE_SIZE) -> None:
        self.output_size = int(output_size)
        from vendor.face_alignment_mtcnn.mtcnn import FaceAlignmentTools

        self.tool = FaceAlignmentTools()

    def extract(self, frame_bgr: Any) -> Any:
        import cv2

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        aligned = self.tool.align(frame_rgb)
        if aligned is None:
            return None
        aligned = cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR)
        return cv2.resize(
            aligned,
            (self.output_size, self.output_size),
            interpolation=cv2.INTER_AREA,
        )


def build_face_cropper() -> MtcnnFaceCropper:
    return MtcnnFaceCropper()


def existing_face_frame_count(face_dir: Path) -> int | None:
    n_frames_path = face_dir / "n_frames"
    if not n_frames_path.is_file():
        return None
    frame_count = int(n_frames_path.read_text(encoding="utf-8").strip())
    if frame_count < 0:
        raise ValueError(f"Invalid n_frames value in: {n_frames_path}")
    return frame_count


def extract_face_frames(
    video_path: Path,
    face_dir: Path,
    overwrite: bool,
    face_cropper: MtcnnFaceCropper,
) -> tuple[int, int, bool]:
    if face_dir.exists() and overwrite:
        shutil.rmtree(face_dir)
    face_dir.mkdir(parents=True, exist_ok=True)

    existing_count = count_frame_files(face_dir)
    if existing_count > 0 and not overwrite:
        write_n_frames(face_dir, existing_count)
        return existing_count, 0, True

    recorded_count = existing_face_frame_count(face_dir)
    if recorded_count is not None and not overwrite:
        return recorded_count, 0, True

    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video for face extraction: {video_path}")

    face_count = 0
    missed_count = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            face = face_cropper.extract(frame)
            if face is None:
                missed_count += 1
                continue
            face_count += 1
            output_path = face_dir / f"{face_count:06d}.jpg"
            if not cv2.imwrite(str(output_path), face):
                raise RuntimeError(f"Could not write extracted face frame: {output_path}")
    finally:
        capture.release()

    write_n_frames(face_dir, face_count)
    return face_count, missed_count, False
