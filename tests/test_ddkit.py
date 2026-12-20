"""Self-contained stdlib tests for deception-dataset-kit."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from core.schema import Sample
from datasets import bagoflies, mu3d, reallife
from datasets.boxoflies.manifest import (
    BoxOfLiesSegment,
    compact_boxoflies_title_key,
    load_boxoflies_manifest,
    write_boxoflies_manifest,
)
from datasets.dolos.download import parse_replacements, parse_time, parse_time_offsets


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCLI(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(REPO_ROOT), *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

    def test_help_and_version(self) -> None:
        self.assertEqual(self._run_cli("--version").returncode, 0)
        self.assertEqual(self._run_cli("--help").returncode, 0)
        for action in ("download", "convert", "split"):
            self.assertEqual(self._run_cli(action, "--help").returncode, 0)
        for ds in ("dolos", "boxoflies"):
            self.assertEqual(self._run_cli("download", ds, "--help").returncode, 0)
        for ds in ("reallife", "dolos", "mu3d", "boxoflies", "bagoflies"):
            self.assertEqual(self._run_cli("convert", ds, "--help").returncode, 0)
            self.assertEqual(self._run_cli("split", ds, "--help").returncode, 0)

    def test_dolos_protocol_split_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = {
                f"vid_{i:02d}": {
                    "subset": "validation",
                    "annotations": {
                        "label": "Truthful" if i % 2 == 0 else "Deceptive",
                        "subject_id": f"00{i}",
                    },
                }
                for i in range(1, 5)
            }
            ds_json = root / "dataset.json"
            ds_json.write_text(
                json.dumps({"labels": ["Truthful", "Deceptive"], "database": db}),
                encoding="utf-8",
            )
            proto = root / "proto"
            proto.mkdir()
            (proto / "train1.csv").write_text("vid_01.mp4\nvid_02.mp4\nvid_03.mp4\n", encoding="utf-8")
            (proto / "test1.csv").write_text("vid_04.mp4\n", encoding="utf-8")

            out_dir = root / "out"
            proc = self._run_cli(
                "split",
                "dolos",
                "--split-strategy",
                "protocol",
                "--protocol-dir",
                str(proto),
                "--dataset-json",
                str(ds_json),
                "--output-dir",
                str(out_dir),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            report = json.loads((out_dir / "split_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["folds"]["fold1"]["training"], 3)
            self.assertEqual(report["folds"]["fold1"]["validation"], 1)


class TestDatasets(unittest.TestCase):
    def test_reallife_identity_map(self) -> None:
        id_map = reallife.load_identity_map()
        self.assertGreater(len(id_map), 50)

    def test_mu3d_filename_parsing(self) -> None:
        self.assertEqual(mu3d.parse_mu3d_video_name("BF001_PT.wmv"), ("BF001", "1PT", "Truthful"))
        self.assertEqual(mu3d.parse_mu3d_video_name("WM012_4PL.wmv"), ("WM012", "4PL", "Deceptive"))

    def test_bagoflies_subject_exclusion(self) -> None:
        self.assertEqual(bagoflies.normalize_subject_id("12"), "User_12")
        s1 = Sample("Truthful", "User_1_run_1", Path("a.mp4"), Path("a.mp4"))
        s2 = Sample("Deceptive", "User_12_run_1", Path("b.mp4"), Path("b.mp4"))
        kept, kept_ids = bagoflies.apply_subject_exclusions(
            [s1, s2],
            {"User_1_run_1": "User_1", "User_12_run_1": "User_12"},
            ["12"],
        )
        self.assertEqual([s.video_id for s in kept], ["User_1_run_1"])
        self.assertEqual(kept_ids, {"User_1_run_1": "User_1"})

    def test_dolos_download_parsers(self) -> None:
        self.assertEqual(parse_time("01:30.5", "02:00"), 90.5)
        self.assertEqual(parse_replacements(["old=new"]), {"old": "new"})
        self.assertEqual(parse_time_offsets(["vid=-2.5"]), {"vid": -2.5})

    def test_boxoflies_manifest_roundtrip(self) -> None:
        self.assertEqual(
            compact_boxoflies_title_key("1. Box of Lies with Emma Stone (Late Night).mp4"),
            "boxoflieswithemmastone",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg = BoxOfLiesSegment(
                label="Truthful",
                video_id="bol_01_guest_001",
                source_media_name="1. Box of Lies with Guest.mp4",
                start_ms=1000,
                end_ms=5000,
                speaker_role="Guest",
                subject_key="Guest",
                source_youtube_id="abc123",
                source_video_path=root / "videos" / "abc123.mp4",
                clip_path=root / "Clips" / "Truthful" / "bol_01_guest_001.mp4",
            )
            manifest_path = root / "boxoflies_segments.json"
            write_boxoflies_manifest([seg], manifest_path, root)
            self.assertEqual(load_boxoflies_manifest(manifest_path, root), [seg])


if __name__ == "__main__":
    unittest.main()
