"""Convert Box of Lies into the project crop layout."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from core.args import add_common_conversion_args, validate_common_conversion_args
from core.media.faces import build_face_cropper
from core.media.frames import read_frame_count
from core.media.pipeline import (
    ConversionStats,
    convert_samples,
    convert_single_sample,
    print_conversion_summary,
)
from core.schema import (
    FACE_DIR_NAME,
    FRAME_DIR_NAME,
    FULL_ANNOTATION_NAME,
    SPECTROGRAM_DIR_NAME,
    WAVEFORM_DIR_NAME,
    build_dataset_payload,
    write_json,
)
from core.splits import write_split_outputs
from datasets.boxoflies.eaf import collect_boxoflies_segments
from datasets.boxoflies.manifest import (
    DEFAULT_BOXOFLIES_MANIFEST_NAME,
    BoxOfLiesSegment,
    as_clip_samples,
    as_source_samples,
    load_boxoflies_manifest,
    subject_ids_for_segments,
)
from datasets.boxoflies.split import split_boxoflies


def outputs_complete_for_segment(
    segment: BoxOfLiesSegment,
    output_root: Path,
    extract_faces: bool,
    extract_spectrograms: bool,
) -> tuple[bool, int | None, int | None]:
    frame_dir = output_root / FRAME_DIR_NAME / segment.video_id
    face_dir = output_root / FACE_DIR_NAME / segment.video_id
    wav_output = output_root / WAVEFORM_DIR_NAME / f"{segment.video_id}.wav"
    spectrogram_output = output_root / SPECTROGRAM_DIR_NAME / f"{segment.video_id}.png"

    frame_count = read_frame_count(frame_dir)
    face_count = read_frame_count(face_dir) if extract_faces else None

    is_complete = (
        frame_count is not None
        and wav_output.is_file()
        and (not extract_spectrograms or spectrogram_output.is_file())
        and (not extract_faces or face_count is not None)
    )
    return is_complete, frame_count, face_count


def clip_segment(source_video_path: Path, start_ms: int, end_ms: int, output_path: Path) -> None:
    from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_subclip

    start_seconds = start_ms / 1000.0
    end_seconds = end_ms / 1000.0
    if output_path.exists():
        output_path.unlink()
    ffmpeg_extract_subclip(
        str(source_video_path),
        start_seconds,
        end_seconds,
        targetname=str(output_path),
    )
    if not output_path.is_file():
        raise RuntimeError(f"Could not create Box of Lies clip: {output_path}")


def convert_boxoflies_segments(
    segments: list[BoxOfLiesSegment],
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

    with tempfile.TemporaryDirectory(prefix="boxoflies_clips_") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        for index, segment in enumerate(segments, start=1):
            if segment.source_video_path is None:
                raise ValueError(
                    f"Box of Lies segment {segment.video_id} is missing source_video_path."
                )

            print(
                f"[{index}/{len(segments)}] {segment.label}/{segment.video_id} "
                f"{segment.source_media_name} {segment.start_ms}-{segment.end_ms}ms"
            )

            if not args.overwrite:
                complete, saved_frame_count, saved_face_count = outputs_complete_for_segment(
                    segment,
                    output_root,
                    extract_faces=extract_faces,
                    extract_spectrograms=extract_spectrograms,
                )
                if complete:
                    total_frames += saved_frame_count or 0
                    skipped_frames += 1
                    if extract_spectrograms:
                        skipped_spectrograms += 1
                    face_status = ""
                    if extract_faces:
                        total_face_frames += saved_face_count or 0
                        skipped_faces += 1
                        face_status = (
                            f", faces={saved_face_count or 0}, face_misses=0, face=skipped"
                        )
                    spectrogram_status = "skipped" if extract_spectrograms else "disabled"
                    print(
                        f"  frames={saved_frame_count or 0}, waveform=skipped, "
                        f"spectrogram={spectrogram_status}{face_status}"
                    )
                    continue

            clip_path = temp_dir / f"{segment.video_id}{segment.source_video_path.suffix or '.mp4'}"
            clip_segment(segment.source_video_path, segment.start_ms, segment.end_ms, clip_path)
            try:
                result = convert_single_sample(
                    video_id=segment.video_id,
                    video_path=clip_path,
                    audio_path=clip_path,
                    output_root=output_root,
                    overwrite=args.overwrite,
                    extract_spectrograms=extract_spectrograms,
                    face_cropper=face_cropper,
                )
            finally:
                if clip_path.exists():
                    clip_path.unlink()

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


def resolve_manifest_path(dataset_root: Path, manifest_path: Path | None) -> Path:
    if manifest_path is None:
        return dataset_root / DEFAULT_BOXOFLIES_MANIFEST_NAME
    return manifest_path.expanduser().resolve()


def resolve_annotations_dir(dataset_root: Path, annotations_dir: Path | None) -> Path:
    if annotations_dir is None:
        return dataset_root / "annotations"
    return annotations_dir.expanduser().resolve()


def resolve_fallback_video_root(dataset_root: Path, video_root: Path | None) -> Path | None:
    if video_root is not None:
        return video_root.expanduser().resolve()
    default_video_root = dataset_root / "videos"
    if default_video_root.is_dir():
        return default_video_root
    return None


def validate_manifest_clips(segments: list[BoxOfLiesSegment], manifest_path: Path) -> None:
    missing: list[str] = []
    for segment in segments:
        if segment.clip_path is None:
            missing.append(f"{segment.video_id}: <missing clip_path>")
        elif not segment.clip_path.is_file():
            missing.append(f"{segment.video_id}: {segment.clip_path}")
    if not missing:
        return
    preview = "\n".join(missing[:10])
    suffix = "" if len(missing) <= 10 else f"\n... and {len(missing) - 10} more"
    raise FileNotFoundError(
        f"Box of Lies manifest {manifest_path} references missing clips:\n{preview}{suffix}"
    )


def add_convert_args(parser: argparse.ArgumentParser) -> None:
    add_common_conversion_args(parser, "Box of Lies")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Box of Lies clip manifest. Defaults to "
            f"<dataset-root>/{DEFAULT_BOXOFLIES_MANIFEST_NAME}."
        ),
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        default=None,
        help=(
            "Optional full-video directory used only when no manifest is available. "
            "Defaults to <dataset-root>/videos when that directory exists."
        ),
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=None,
        help="Annotation directory. Defaults to <dataset-root>/annotations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for Box of Lies stratified random folds.",
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=5,
        help="Number of Box of Lies stratified random folds to generate.",
    )


def run_convert(args: argparse.Namespace) -> int:
    validate_common_conversion_args(args)
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    annotations_dir = resolve_annotations_dir(dataset_root, args.annotations_dir)
    manifest_path = resolve_manifest_path(dataset_root, args.manifest)
    video_root = resolve_fallback_video_root(dataset_root, args.video_root)

    output_root.mkdir(parents=True, exist_ok=True)

    if manifest_path.is_file():
        segments = load_boxoflies_manifest(manifest_path, dataset_root)
        validate_manifest_clips(segments, manifest_path)
        samples = as_clip_samples(segments)
        print(f"Using Box of Lies manifest: {manifest_path}")
        stats = convert_samples(samples=samples, output_root=output_root, args=args)
    else:
        if video_root is None:
            raise FileNotFoundError(
                f"Box of Lies manifest not found: {manifest_path}. "
                "Run `python . download boxoflies` first, or pass --video-root "
                "for direct full-video conversion."
            )
        segments = collect_boxoflies_segments(annotations_dir, video_root=video_root)
        samples = as_source_samples(segments)
        print(f"Manifest not found; converting directly from full videos under: {video_root}")
        stats = convert_boxoflies_segments(segments=segments, output_root=output_root, args=args)

    payload = build_dataset_payload(samples, subject_ids=subject_ids_for_segments(segments))
    json_path = output_root / args.json_name

    if args.skip_splits:
        write_json(payload, json_path)
    else:
        write_split_outputs(
            base_payload=payload,
            output_dir=output_root,
            source_path=output_root / FULL_ANNOTATION_NAME,
            split_fn=lambda p, out: split_boxoflies(
                p,
                out,
                seed=args.seed,
                num_folds=args.num_folds,
            ),
        )

    print_conversion_summary(
        item_label="clips",
        item_count=len(segments),
        stats=stats,
        args=args,
        output_root=output_root,
        json_path=json_path,
    )
    return 0
