"""Shared sample-to-crop-layout conversion loop and summary reporting."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.media.audio import convert_audio, extract_audio_wav
from core.media.faces import build_face_cropper, extract_face_frames
from core.media.frames import extract_frames
from core.schema import (
    FACE_DIR_NAME,
    FRAME_DIR_NAME,
    SPECTROGRAM_DIR_NAME,
    WAVEFORM_DIR_NAME,
    Sample,
)


@dataclass(frozen=True)
class SampleConversionResult:
    frame_count: int
    frames_skipped: bool
    wav_skipped: bool
    spectrogram_skipped: bool
    face_count: int
    face_misses: int
    faces_skipped: bool


@dataclass(frozen=True)
class ConversionStats:
    total_frames: int
    skipped_frames: int
    skipped_spectrograms: int
    total_face_frames: int
    skipped_faces: int


def convert_single_sample(
    *,
    video_id: str,
    video_path: Path,
    audio_path: Path,
    output_root: Path,
    overwrite: bool,
    extract_spectrograms: bool,
    face_cropper: Any | None,
) -> SampleConversionResult:
    """Convert one media clip into frames, waveform, and optional spectrogram/faces."""
    frame_dir = output_root / FRAME_DIR_NAME / video_id
    face_dir = output_root / FACE_DIR_NAME / video_id
    wav_output = output_root / WAVEFORM_DIR_NAME / f"{video_id}.wav"
    audio_output = output_root / SPECTROGRAM_DIR_NAME / f"{video_id}.png"

    frame_count, frames_skipped = extract_frames(
        video_path=video_path,
        frame_dir=frame_dir,
        overwrite=overwrite,
    )
    wav_skipped = extract_audio_wav(
        media_path=audio_path,
        output_path=wav_output,
        overwrite=overwrite,
    )

    spectrogram_skipped = False
    spectrogram_status = "disabled"
    if extract_spectrograms:
        spectrogram_skipped = convert_audio(
            audio_path=wav_output,
            output_path=audio_output,
            overwrite=overwrite,
        )
        spectrogram_status = "skipped" if spectrogram_skipped else "written"

    face_count = 0
    face_misses = 0
    faces_skipped = False
    face_status = ""
    if face_cropper is not None:
        face_count, face_misses, faces_skipped = extract_face_frames(
            video_path=video_path,
            face_dir=face_dir,
            overwrite=overwrite,
            face_cropper=face_cropper,
        )
        face_status = (
            f", faces={face_count}, face_misses={face_misses}, "
            f"face={'skipped' if faces_skipped else 'written'}"
        )

    wav_status = "skipped" if wav_skipped else "written"
    print(
        f"  frames={frame_count}, waveform={wav_status}, "
        f"spectrogram={spectrogram_status}{face_status}"
    )

    return SampleConversionResult(
        frame_count=frame_count,
        frames_skipped=frames_skipped,
        wav_skipped=wav_skipped,
        spectrogram_skipped=spectrogram_skipped,
        face_count=face_count,
        face_misses=face_misses,
        faces_skipped=faces_skipped,
    )


def convert_samples(
    samples: list[Sample],
    output_root: Path,
    args: argparse.Namespace,
) -> ConversionStats:
    total_frames = 0
    total_face_frames = 0
    skipped_frames = 0
    skipped_faces = 0
    skipped_spectrograms = 0
    extract_faces = bool(getattr(args, "extract_faces", False))
    extract_spectrograms = bool(getattr(args, "extract_spectrograms", False))
    face_cropper = build_face_cropper() if extract_faces else None

    for index, sample in enumerate(samples, start=1):
        print(f"[{index}/{len(samples)}] {sample.label}/{sample.video_id}")
        result = convert_single_sample(
            video_id=sample.video_id,
            video_path=sample.video_path,
            audio_path=sample.audio_path,
            output_root=output_root,
            overwrite=args.overwrite,
            extract_spectrograms=extract_spectrograms,
            face_cropper=face_cropper,
        )
        total_frames += result.frame_count
        skipped_frames += int(result.frames_skipped)
        skipped_spectrograms += int(result.spectrogram_skipped)
        total_face_frames += result.face_count
        skipped_faces += int(result.faces_skipped)

    return ConversionStats(
        total_frames=total_frames,
        skipped_frames=skipped_frames,
        skipped_spectrograms=skipped_spectrograms,
        total_face_frames=total_face_frames,
        skipped_faces=skipped_faces,
    )


def print_conversion_summary(
    *,
    item_label: str,
    item_count: int,
    stats: ConversionStats,
    args: argparse.Namespace,
    output_root: Path,
    json_path: Path,
    split_strategy: str | None = None,
) -> None:
    summary = (
        f"Done. {item_label}={item_count}, "
        f"frames={stats.total_frames}, skipped_frame_dirs={stats.skipped_frames}"
    )
    if args.extract_spectrograms:
        summary += f", skipped_spectrograms={stats.skipped_spectrograms}"
    else:
        summary += ", spectrograms=disabled"
    if args.extract_faces:
        summary += f", faces={stats.total_face_frames}, skipped_face_dirs={stats.skipped_faces}"
    print(summary)

    if args.skip_splits:
        print(f"Annotation JSON: {json_path}")
    elif split_strategy:
        print(f"Fold JSON files ({split_strategy}): {output_root / 'dataset_fold*.json'}")
    else:
        print(f"Fold JSON files: {output_root / 'dataset_fold*.json'}")
