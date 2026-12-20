"""Regression tests for the Box of Lies fallback fixes and DOLOS diagnostics."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from xml.sax.saxutils import escape, quoteattr

from datasets.boxoflies import download as boxoflies_download
from datasets.boxoflies.convert import clip_segment, resolve_fallback_video_map
from datasets.boxoflies.eaf import collect_boxoflies_segments
from datasets.boxoflies.manifest import (
    DEFAULT_BOXOFLIES_MANIFEST_NAME,
    BoxOfLiesSegment,
    write_boxoflies_manifest,
)
from datasets.boxoflies.video_map import (
    DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME,
    build_video_map_layers,
    load_boxoflies_video_map,
    load_boxoflies_video_map_layers,
    write_boxoflies_video_sources,
)
from datasets.dolos.convert import collect_dolos_samples
from datasets.dolos.split import resolve_dolos_protocol_dir


REPO_ROOT = Path(__file__).resolve().parents[1]
FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def _has_moviepy_editor() -> bool:
    """Return True when moviepy 1.x with the moviepy.editor module is installed.

    ``find_spec("moviepy.editor")`` raises ModuleNotFoundError when the parent
    ``moviepy`` package is absent, so the lookup is guarded.
    """
    try:
        return importlib.util.find_spec("moviepy.editor") is not None
    except ModuleNotFoundError:
        return False


MEDIA_NAME = "14. Box of Lies with Kerry Washington.mp4"
YT_ID = "rH-_H5t6HVM"


def write_synthetic_eaf(
    path: Path,
    media_name: str,
    start_ms: int = 500,
    end_ms: int = 2500,
) -> None:
    relative_url = quoteattr(f"../videos/{media_name}")
    absolute_url = quoteattr(f"file:///C:/videos/{media_name}")
    xml_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<ANNOTATION_DOCUMENT FORMAT="3.0">',
        '  <HEADER MEDIA_FILE="" TIME_UNITS="milliseconds">',
        f'    <MEDIA_DESCRIPTOR MEDIA_URL={absolute_url} MIME_TYPE="video/mp4" '
        f"RELATIVE_MEDIA_URL={relative_url}/>",
        "  </HEADER>",
        "  <TIME_ORDER>",
        f'    <TIME_SLOT TIME_SLOT_ID="ts1" TIME_VALUE="{start_ms}"/>',
        f'    <TIME_SLOT TIME_SLOT_ID="ts2" TIME_VALUE="{end_ms}"/>',
        "  </TIME_ORDER>",
        '  <TIER TIER_ID="Veracity_description">',
        '    <ANNOTATION><ALIGNABLE_ANNOTATION TIME_SLOT_REF1="ts1" TIME_SLOT_REF2="ts2">'
        "<ANNOTATION_VALUE>lie</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>",
        "  </TIER>",
        '  <TIER TIER_ID="Describer_Object">',
        '    <ANNOTATION><ALIGNABLE_ANNOTATION TIME_SLOT_REF1="ts1" TIME_SLOT_REF2="ts2">'
        "<ANNOTATION_VALUE>Guest</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>",
        "  </TIER>",
        "</ANNOTATION_DOCUMENT>",
    ]
    path.write_text("\n".join(xml_lines), encoding="utf-8")


def make_title_mapping_segment(youtube_id: str = YT_ID) -> BoxOfLiesSegment:
    return BoxOfLiesSegment(
        label="Deceptive",
        video_id="bol_14_guest_001",
        source_media_name=MEDIA_NAME,
        start_ms=1000,
        end_ms=5000,
        speaker_role="Guest",
        subject_key="Kerry Washington",
        source_youtube_id=youtube_id,
    )


def write_minimal_xlsx(path: Path, rows: list[list[str]]) -> None:
    sheet_rows: list[str] = []
    for row_index, row in enumerate(rows, start=1):
        cells: list[str] = []
        for column_index, value in enumerate(row):
            column = chr(ord("A") + column_index)
            cells.append(
                f'<c r="{column}{row_index}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
            )
        sheet_rows.append(f'<row r="{row_index}">{"".join(cells)}</row>')
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows)}</sheetData></worksheet>'
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def make_synthetic_video(path: Path, seconds: float = 3.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(FFMPEG),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=160x120:rate=30000/1001:duration={seconds}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=44100:duration={seconds}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        "-shortest",
        str(path),
    ]
    subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def probe_video_stream(path: Path) -> dict[str, str]:
    proc = subprocess.run(
        [
            str(FFPROBE),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    info = json.loads(proc.stdout)
    return info["streams"][0]


def write_dolos_dataset_json(path: Path) -> None:
    database = {
        f"vid_{index:02d}": {
            "subset": "validation",
            "annotations": {
                "label": "Truthful" if index % 2 == 0 else "Deceptive",
                "subject_id": f"00{index}",
            },
        }
        for index in range(1, 5)
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"labels": ["Truthful", "Deceptive"], "database": database}),
        encoding="utf-8",
    )


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


class TestBoxOfLiesFallbackMapping(unittest.TestCase):
    def test_unmapped_real_layout_is_actionable_and_persisted_map_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations"
            videos = root / "videos"
            annotations.mkdir()
            videos.mkdir()
            write_synthetic_eaf(annotations / "14.BoL.An.Tr.eaf", MEDIA_NAME)
            (videos / f"{YT_ID}.mp4").write_bytes(b"placeholder")

            with self.assertRaises(FileNotFoundError) as context:
                collect_boxoflies_segments(annotations, video_root=videos)
            message = str(context.exception)
            self.assertIn("Could not resolve 1 Box of Lies source video(s)", message)
            self.assertIn(MEDIA_NAME, message)
            self.assertIn("--video-map", message)
            self.assertIn(DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME, message)

            sources_path = root / DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME
            segment = make_title_mapping_segment()
            self.assertTrue(write_boxoflies_video_sources([segment, segment], sources_path))
            payload = json.loads(sources_path.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["sources"],
                [{"source_media_name": MEDIA_NAME, "source_youtube_id": YT_ID}],
            )

            video_map = resolve_fallback_video_map(root, videos, None)
            self.assertIsNotNone(video_map)
            self.assertEqual(video_map.source_paths, (sources_path.resolve(),))
            segments = collect_boxoflies_segments(
                annotations,
                video_root=videos,
                video_map=video_map,
            )
            self.assertEqual(len(segments), 1)
            resolved = segments[0]
            self.assertEqual(resolved.video_id, "bol_14_guest_001")
            self.assertEqual(resolved.label, "Deceptive")
            self.assertEqual(resolved.speaker_role, "Guest")
            self.assertEqual(resolved.subject_key, "Kerry Washington")
            self.assertEqual(resolved.source_video_path, videos / f"{YT_ID}.mp4")

    def test_title_named_video_still_resolves_without_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations"
            videos = root / "videos"
            annotations.mkdir()
            videos.mkdir()
            write_synthetic_eaf(annotations / "14.BoL.An.Tr.eaf", MEDIA_NAME)
            (videos / MEDIA_NAME).write_bytes(b"placeholder")
            segments = collect_boxoflies_segments(annotations, video_root=videos)
            self.assertEqual(segments[0].source_video_path, videos / MEDIA_NAME)

    def test_user_map_shapes_relative_paths_and_ambiguity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations"
            videos = root / "videos"
            annotations.mkdir()
            videos.mkdir()
            write_synthetic_eaf(annotations / "14.BoL.An.Tr.eaf", MEDIA_NAME)
            (videos / f"{YT_ID}.mp4").write_bytes(b"placeholder")

            flat_path = root / "flat_map.json"
            flat_path.write_text(
                json.dumps({"Box of Lies with Kerry Washington": YT_ID}),
                encoding="utf-8",
            )
            self.assertEqual(load_boxoflies_video_map(flat_path), {"Box of Lies with Kerry Washington": YT_ID})
            segments = collect_boxoflies_segments(
                annotations,
                video_root=videos,
                video_map=load_boxoflies_video_map_layers([flat_path]),
            )
            self.assertEqual(segments[0].source_video_path, videos / f"{YT_ID}.mp4")

            manifest_map = root / "manifest_map.json"
            manifest_map.write_text(
                json.dumps(
                    {
                        "dataset": "boxoflies",
                        "clips": [
                            {
                                "source_media_name": MEDIA_NAME,
                                "source_youtube_id": YT_ID,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(load_boxoflies_video_map(manifest_map), {MEDIA_NAME: YT_ID})

            maps_dir = root / "maps"
            maps_dir.mkdir()
            relative_map = maps_dir / "relative.json"
            relative_map.write_text(
                json.dumps({MEDIA_NAME: "../videos/rH-_H5t6HVM.mp4"}),
                encoding="utf-8",
            )
            loaded = load_boxoflies_video_map(relative_map)
            self.assertEqual(loaded, {MEDIA_NAME: str((videos / f"{YT_ID}.mp4").resolve())})
            segments = collect_boxoflies_segments(
                annotations,
                video_root=videos,
                video_map=load_boxoflies_video_map_layers([relative_map]),
            )
            self.assertEqual(segments[0].source_video_path, (videos / f"{YT_ID}.mp4").resolve())

            ambiguous = {
                MEDIA_NAME: "AAAAAAAAAAA",
                "Box of Lies with Kerry Washington": "BBBBBBBBBBB",
            }
            with self.assertRaisesRegex(ValueError, "Ambiguous Box of Lies video map"):
                build_video_map_layers([ambiguous])

    def test_mapped_youtube_id_without_video_file_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations"
            videos = root / "videos"
            annotations.mkdir()
            videos.mkdir()
            write_synthetic_eaf(annotations / "14.BoL.An.Tr.eaf", MEDIA_NAME)
            (videos / "OTHERVIDEO1.mp4").write_bytes(b"placeholder")
            map_path = root / "map.json"
            map_path.write_text(json.dumps({MEDIA_NAME: "MISSINGVID1"}), encoding="utf-8")
            with self.assertRaises(FileNotFoundError) as context:
                collect_boxoflies_segments(
                    annotations,
                    video_root=videos,
                    video_map=load_boxoflies_video_map_layers([map_path]),
                )
            message = str(context.exception)
            self.assertIn("MISSINGVID1", message)
            self.assertIn("MISSINGVID1.mp4", message)
            self.assertIn("no matching video file", message)

    def test_explicit_video_map_overrides_persisted_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations"
            videos = root / "videos"
            annotations.mkdir()
            videos.mkdir()
            write_synthetic_eaf(annotations / "14.BoL.An.Tr.eaf", MEDIA_NAME)
            (videos / "WRONGID1234.mp4").write_bytes(b"wrong")
            (videos / f"{YT_ID}.mp4").write_bytes(b"right")
            write_boxoflies_video_sources(
                [make_title_mapping_segment("WRONGID1234")],
                root / DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME,
            )
            user_map = root / "user_map.json"
            user_map.write_text(json.dumps({MEDIA_NAME: YT_ID}), encoding="utf-8")
            merged = resolve_fallback_video_map(root, videos, user_map)
            self.assertEqual(merged.source_paths[-1], user_map.resolve())
            segments = collect_boxoflies_segments(
                annotations,
                video_root=videos,
                video_map=merged,
            )
            self.assertEqual(segments[0].source_video_path, videos / f"{YT_ID}.mp4")

    def test_missing_explicit_video_map_file_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            videos = root / "videos"
            videos.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "--video-map file not found"):
                resolve_fallback_video_map(root, videos, root / "missing_map.json")


class TestBoxOfLiesDownloadTitleMapPersistence(unittest.TestCase):
    def _args(self, root: Path, annotations: Path, manifest_path: Path) -> SimpleNamespace:
        return SimpleNamespace(
            dataset_root=root,
            annotations_dir=annotations,
            source_dir=root / "videos",
            clips_dir=root / "Clips",
            manifest=manifest_path,
            refresh_manifest=False,
            playlist_url="https://www.youtube.com/playlist?list=test",
            yt_dlp=["yt-dlp"],
        )

    def test_new_download_manifest_persists_title_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations"
            annotations.mkdir()
            write_synthetic_eaf(annotations / "14.BoL.An.Tr.eaf", MEDIA_NAME)
            manifest_path = root / DEFAULT_BOXOFLIES_MANIFEST_NAME
            args = self._args(root, annotations, manifest_path)
            entries = [
                boxoflies_download.PlaylistEntry(
                    yt_id=YT_ID,
                    title="Box of Lies with Kerry Washington",
                    web_url=f"https://www.youtube.com/watch?v={YT_ID}",
                )
            ]
            with mock.patch.object(
                boxoflies_download,
                "read_playlist_entries",
                return_value=entries,
            ):
                segments = boxoflies_download.ensure_manifest_segments(args)
            self.assertEqual(len(segments), 1)
            self.assertEqual(segments[0].source_youtube_id, YT_ID)
            self.assertTrue(manifest_path.is_file())
            sources_path = root / DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME
            self.assertTrue(sources_path.is_file())
            self.assertEqual(
                load_boxoflies_video_map(sources_path),
                {MEDIA_NAME: YT_ID},
            )

    def test_existing_manifest_is_reused_and_backfills_title_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "annotations"
            annotations.mkdir()
            manifest_path = root / DEFAULT_BOXOFLIES_MANIFEST_NAME
            segment = BoxOfLiesSegment(
                label="Deceptive",
                video_id="bol_14_guest_001",
                source_media_name=MEDIA_NAME,
                start_ms=1000,
                end_ms=5000,
                speaker_role="Guest",
                subject_key="Kerry Washington",
                source_youtube_id=YT_ID,
                source_video_path=root / "videos" / f"{YT_ID}.mp4",
                clip_path=root / "Clips" / "Deceptive" / "bol_14_guest_001.mp4",
            )
            write_boxoflies_manifest([segment], manifest_path, root, playlist_url="https://example.test/p")
            manifest_before = manifest_path.read_text(encoding="utf-8")
            args = self._args(root, annotations, manifest_path)
            args.yt_dlp = ["definitely-not-installed-yt-dlp"]
            segments = boxoflies_download.ensure_manifest_segments(args)
            self.assertEqual(len(segments), 1)
            self.assertEqual(segments[0].source_youtube_id, YT_ID)
            sources_path = root / DEFAULT_BOXOFLIES_VIDEO_SOURCES_NAME
            self.assertTrue(sources_path.is_file())
            self.assertEqual(load_boxoflies_video_map(sources_path), {MEDIA_NAME: YT_ID})
            self.assertEqual(manifest_path.read_text(encoding="utf-8"), manifest_before)


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg and ffprobe are required")
class TestBoxOfLiesFallbackClipNormalization(unittest.TestCase):
    def test_clip_segment_matches_downloader_normalization(self) -> None:
        from core.media.ffmpeg import cut_clip_with_ffmpeg

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source_29_97.mp4"
            make_synthetic_video(source)
            source_stream = probe_video_stream(source)
            self.assertEqual(source_stream["r_frame_rate"], "30000/1001")

            start_ms, end_ms = 500, 2500
            fallback_output = root / "fallback.mp4"
            reference_output = root / "reference.mp4"
            clip_segment(source, start_ms, end_ms, fallback_output)
            status, message = cut_clip_with_ffmpeg(
                ffmpeg=str(FFMPEG),
                ffprobe=str(FFPROBE),
                input_value=str(source),
                output_path=reference_output,
                start_seconds=start_ms / 1000.0,
                duration_seconds=(end_ms - start_ms) / 1000.0,
                overwrite=True,
            )
            self.assertEqual(status, "downloaded", message)

            fallback_stream = probe_video_stream(fallback_output)
            reference_stream = probe_video_stream(reference_output)
            for stream in (fallback_stream, reference_stream):
                self.assertEqual(stream["codec_name"], "h264")
                self.assertEqual(stream["r_frame_rate"], "25/1")
                self.assertEqual(stream["avg_frame_rate"], "25/1")
            self.assertEqual(fallback_stream["nb_frames"], reference_stream["nb_frames"])
            self.assertEqual(int(fallback_stream["nb_frames"]), 50)


@unittest.skipUnless(
    FFMPEG
    and FFPROBE
    and importlib.util.find_spec("cv2") is not None
    and _has_moviepy_editor(),
    "ffmpeg, ffprobe, OpenCV, and moviepy (<2, with moviepy.editor) are required",
)
class TestBoxOfLiesFallbackCLI(unittest.TestCase):
    def test_fallback_cli_with_real_name_layout_and_video_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "dataset"
            annotations = root / "annotations"
            videos = root / "videos"
            annotations.mkdir(parents=True)
            videos.mkdir()
            write_synthetic_eaf(annotations / "14.BoL.An.Tr.eaf", MEDIA_NAME)
            make_synthetic_video(videos / f"{YT_ID}.mp4", seconds=3.0)

            output_without_map = base / "out_without_map"
            proc = run_cli(
                "convert",
                "boxoflies",
                "--dataset-root",
                str(root),
                "--output-root",
                str(output_without_map),
                "--skip-splits",
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("--video-map", proc.stderr)
            self.assertIn(MEDIA_NAME, proc.stderr)
            self.assertFalse((output_without_map / "dataset.json").exists())

            map_path = base / "user_map.json"
            map_path.write_text(json.dumps({MEDIA_NAME: YT_ID}), encoding="utf-8")
            output_root = base / "out_with_map"
            proc = run_cli(
                "convert",
                "boxoflies",
                "--dataset-root",
                str(root),
                "--output-root",
                str(output_root),
                "--skip-splits",
                "--video-map",
                str(map_path),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            payload = json.loads((output_root / "dataset.json").read_text(encoding="utf-8"))
            self.assertEqual(list(payload["database"].keys()), ["bol_14_guest_001"])
            self.assertEqual(
                payload["database"]["bol_14_guest_001"]["annotations"]["label"],
                "Deceptive",
            )
            frame_dir = output_root / "visual" / "frames" / "bol_14_guest_001"
            frame_count = int((frame_dir / "n_frames").read_text(encoding="utf-8").strip())
            self.assertAlmostEqual(frame_count, 50, delta=1)
            self.assertEqual(len(list(frame_dir.glob("*.jpg"))), frame_count)
            self.assertTrue(
                (output_root / "audio" / "waveforms" / "bol_14_guest_001.wav").is_file()
            )


class TestDolosDiagnostics(unittest.TestCase):
    DOLOS_HEADER = [
        "File name of the video clip",
        'Label "truth" or "deception"',
        "Participants name",
    ]

    def _make_root(
        self,
        root: Path,
        clips: list[str],
    ) -> tuple[Path, Path]:
        clips_dir = root / "Clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        for name in clips:
            (clips_dir / name).write_bytes(b"placeholder")
        metadata_path = root / "Dolos.xlsx"
        write_minimal_xlsx(
            metadata_path,
            [self.DOLOS_HEADER, ["AN_WILTY_EP15_truth1.mp4", "truth", "Alice"]],
        )
        return root, metadata_path

    def test_all_unmatched_clips_report_missing_metadata_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, metadata_path = self._make_root(
                Path(tmp) / "all_unknown",
                ["UNKNOWN_CLIP_999.mp4"],
            )
            with self.assertRaises(ValueError) as context:
                collect_dolos_samples(root, metadata_path)
            message = str(context.exception)
            self.assertIn("DOLOS metadata is missing converted clip ids", message)
            self.assertIn("UNKNOWN_CLIP_999", message)
            self.assertNotIn("No videos found", message)

    def test_mixed_and_valid_clips_keep_existing_behaviour(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mixed_root, mixed_metadata = self._make_root(
                Path(tmp) / "mixed",
                ["AN_WILTY_EP15_truth1.mp4", "UNKNOWN_CLIP_999.mp4"],
            )
            with self.assertRaises(ValueError) as context:
                collect_dolos_samples(mixed_root, mixed_metadata)
            self.assertIn("UNKNOWN_CLIP_999", str(context.exception))

            valid_root, valid_metadata = self._make_root(
                Path(tmp) / "valid",
                ["AN_WILTY_EP15_truth1.mp4"],
            )
            samples = collect_dolos_samples(valid_root, valid_metadata)
            self.assertEqual(
                [(sample.video_id, sample.label) for sample in samples],
                [("AN_WILTY_EP15_truth1", "Truthful")],
            )

    def test_empty_clip_directory_still_reports_no_videos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, metadata_path = self._make_root(Path(tmp) / "empty", [])
            with self.assertRaises(RuntimeError) as context:
                collect_dolos_samples(root, metadata_path)
            self.assertIn("No videos found under", str(context.exception))


class TestDolosSplitProtocolResolution(unittest.TestCase):
    def test_resolution_order_and_explicit_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            crop = base / "DOLOS-crop"
            crop.mkdir()
            dataset_json = crop / "dataset.json"
            self.assertIsNone(resolve_dolos_protocol_dir(None, None, dataset_json))

            adjacent = crop / "Training_Protocols"
            adjacent.mkdir()
            self.assertEqual(
                resolve_dolos_protocol_dir(None, None, dataset_json),
                adjacent.resolve(),
            )
            source = base / "custom-source"
            source_protocols = source / "Training_Protocols"
            source_protocols.mkdir(parents=True)
            self.assertEqual(
                resolve_dolos_protocol_dir(None, source, dataset_json),
                source_protocols.resolve(),
            )
            explicit = base / "explicit-protocols"
            explicit.mkdir()
            self.assertEqual(
                resolve_dolos_protocol_dir(explicit, source, dataset_json),
                explicit.resolve(),
            )
            sibling = base / "DOLOS" / "Training_Protocols"
            sibling.mkdir(parents=True)
            adjacent.rmdir()
            self.assertEqual(
                resolve_dolos_protocol_dir(None, None, dataset_json),
                sibling.resolve(),
            )

    def test_cli_default_protocol_dir_from_dataset_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "DOLOS"
            protocols = source / "Training_Protocols"
            protocols.mkdir(parents=True)
            (protocols / "train_fold1.csv").write_text(
                "vid_01.mp4\nvid_02.mp4\nvid_03.mp4\n", encoding="utf-8"
            )
            (protocols / "test_fold1.csv").write_text("vid_04.mp4\n", encoding="utf-8")
            dataset_json = base / "DOLOS-crop" / "dataset.json"
            write_dolos_dataset_json(dataset_json)
            output_dir = base / "out"
            proc = run_cli(
                "split",
                "dolos",
                "--dataset-root",
                str(source),
                "--dataset-json",
                str(dataset_json),
                "--output-dir",
                str(output_dir),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            report = json.loads((output_dir / "split_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["protocol_dir"], str(protocols.resolve()))
            self.assertEqual(report["folds"]["fold1"]["training"], 3)
            self.assertEqual(report["folds"]["fold1"]["validation"], 1)

    def test_cli_infers_protocol_dir_for_crop_sibling_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            protocols = base / "DOLOS" / "Training_Protocols"
            protocols.mkdir(parents=True)
            (protocols / "train1.csv").write_text("vid_01.mp4\nvid_02.mp4\n", encoding="utf-8")
            (protocols / "test1.csv").write_text("vid_03.mp4\nvid_04.mp4\n", encoding="utf-8")
            dataset_json = base / "DOLOS-crop" / "dataset.json"
            write_dolos_dataset_json(dataset_json)
            output_dir = base / "DOLOS-crop"
            proc = run_cli(
                "split",
                "dolos",
                "--dataset-json",
                str(dataset_json),
                "--output-dir",
                str(output_dir),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            report = json.loads((output_dir / "split_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["protocol_dir"], str(protocols.resolve()))
            self.assertEqual(report["folds"]["fold1"]["training"], 2)
            self.assertEqual(report["folds"]["fold1"]["validation"], 2)

    def test_cli_missing_protocol_dir_error_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dataset_json = base / "output" / "dataset.json"
            write_dolos_dataset_json(dataset_json)
            proc = run_cli(
                "split",
                "dolos",
                "--dataset-json",
                str(dataset_json),
                "--output-dir",
                str(base / "split_out"),
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("--protocol-dir", proc.stderr)
            self.assertIn("--dataset-root", proc.stderr)
            self.assertIn("Training_Protocols", proc.stderr)
            self.assertNotIn("--protocol-dir is required", proc.stderr)


if __name__ == "__main__":
    unittest.main()
