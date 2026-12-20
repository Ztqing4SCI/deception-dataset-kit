"""Regression tests for the Bag-of-Lies default User_12 license exclusion policy."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from core.schema import Sample
from datasets import bagoflies


REPO_ROOT = Path(__file__).resolve().parents[1]
_BAG_OF_LIES_ROOT_ENV = os.environ.get("BAG_OF_LIES_ROOT", "").strip()
REAL_BAG_ROOT: Path | None = (
    Path(_BAG_OF_LIES_ROOT_ENV).expanduser() if _BAG_OF_LIES_ROOT_ENV else None
)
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


KNOWN_SUBJECTS = {"User_0", "User_5", "User_12", "User_21"}


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def make_tiny_video(path: Path, seconds: float = 1.5) -> None:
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
        f"testsrc=size=160x120:rate=25:duration={seconds}",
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


class TestBagOfLiesExclusionPolicy(unittest.TestCase):
    def test_default_excludes_user12(self) -> None:
        self.assertEqual(bagoflies.resolve_subject_exclusions(KNOWN_SUBJECTS, None), ["User_12"])

    def test_include_user12_restores_only_the_default_exclusion(self) -> None:
        self.assertEqual(
            bagoflies.resolve_subject_exclusions(KNOWN_SUBJECTS, None, include_user12=True),
            [],
        )

    def test_additional_exclusions_are_appended_and_normalized(self) -> None:
        self.assertEqual(
            bagoflies.resolve_subject_exclusions(KNOWN_SUBJECTS, ["5"]),
            ["User_5", "User_12"],
        )
        self.assertEqual(
            bagoflies.resolve_subject_exclusions(KNOWN_SUBJECTS, ["21,User_5"]),
            ["User_5", "User_12", "User_21"],
        )
        self.assertEqual(
            bagoflies.resolve_subject_exclusions(KNOWN_SUBJECTS, ["5"], include_user12=True),
            ["User_5"],
        )

    def test_explicit_exclusion_of_12_wins_over_include_flag(self) -> None:
        for spelling in (["12"], ["User_12"], ["5,User_12"]):
            with self.subTest(spelling=spelling):
                resolved = bagoflies.resolve_subject_exclusions(
                    KNOWN_SUBJECTS,
                    spelling,
                    include_user12=True,
                )
                self.assertIn("User_12", resolved)

    def test_default_is_noop_when_user12_is_absent(self) -> None:
        known = {"User_0", "User_5"}
        self.assertEqual(bagoflies.resolve_subject_exclusions(known, None), [])
        self.assertEqual(
            bagoflies.resolve_subject_exclusions(known, None, include_user12=True),
            [],
        )

    def test_unknown_explicit_subject_is_still_rejected(self) -> None:
        for include in (False, True):
            with self.subTest(include_user12=include):
                with self.assertRaisesRegex(
                    ValueError,
                    "--exclude-subject not found in Annotations.csv: User_99",
                ):
                    bagoflies.resolve_subject_exclusions(
                        KNOWN_SUBJECTS,
                        ["99"],
                        include_user12=include,
                    )

    def test_excluding_every_sample_reports_default_policy(self) -> None:
        samples = [
            Sample("Truthful", "User_12_run_0", Path("a.mp4"), Path("a.mp4")),
        ]
        subject_ids = {"User_12_run_0": "User_12"}
        excluded = bagoflies.resolve_subject_exclusions({"User_12"}, None)
        self.assertEqual(excluded, ["User_12"])
        with self.assertRaisesRegex(
            RuntimeError,
            "All Bag-of-Lies samples were excluded.*--include-user12",
        ):
            bagoflies.apply_subject_exclusions(samples, subject_ids, excluded)


class TestBagOfLiesCLIHelp(unittest.TestCase):
    def test_convert_help_documents_license_policy_and_conflict_rule(self) -> None:
        proc = run_cli("convert", "bagoflies", "--help")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        help_text = " ".join(proc.stdout.split())
        self.assertIn("--include-user12", help_text)
        self.assertIn("User_12 is excluded by default", help_text)
        self.assertIn("forbids using User_12 in any publication or derived work", help_text)
        self.assertIn("reproduce legacy reference outputs", help_text)
        self.assertIn("responsible for license compliance", help_text)
        self.assertIn("--exclude-subject 12 keeps User_12 excluded", help_text)
        self.assertIn("Explicit exclusions always win", help_text)


@unittest.skipUnless(
    REAL_BAG_ROOT is not None and (REAL_BAG_ROOT / "Annotations.csv").is_file(),
    "BAG_OF_LIES_ROOT is not set or does not point to a directory containing Annotations.csv",
)
class TestRealBagAnnotationsCounts(unittest.TestCase):
    def test_full_real_annotations_325_to_315_and_35_to_34(self) -> None:
        assert REAL_BAG_ROOT is not None
        samples, subject_ids = bagoflies.collect_bagoflies_samples(REAL_BAG_ROOT)
        known_subjects = set(subject_ids.values())
        self.assertEqual(len(samples), 325)
        self.assertEqual(len(known_subjects), 35)
        self.assertEqual(
            sum(1 for sample in samples if subject_ids[sample.video_id] == "User_12"),
            10,
        )

        excluded = bagoflies.resolve_subject_exclusions(known_subjects, None)
        self.assertEqual(excluded, ["User_12"])
        kept_samples, kept_ids = bagoflies.apply_subject_exclusions(
            samples,
            subject_ids,
            excluded,
        )
        self.assertEqual(len(kept_samples), 315)
        self.assertEqual(len(set(kept_ids.values())), 34)
        self.assertNotIn("User_12", set(kept_ids.values()))

        included_exclusions = bagoflies.resolve_subject_exclusions(
            known_subjects,
            None,
            include_user12=True,
        )
        self.assertEqual(included_exclusions, [])
        all_samples, all_ids = bagoflies.apply_subject_exclusions(
            samples,
            subject_ids,
            included_exclusions,
        )
        self.assertEqual(len(all_samples), 325)
        self.assertEqual(len(set(all_ids.values())), 35)
        self.assertEqual(set(all_ids.values()), known_subjects)

        conflict_exclusions = bagoflies.resolve_subject_exclusions(
            known_subjects,
            ["User_12"],
            include_user12=True,
        )
        conflict_samples, conflict_ids = bagoflies.apply_subject_exclusions(
            samples,
            subject_ids,
            conflict_exclusions,
        )
        self.assertEqual(len(conflict_samples), 315)
        self.assertEqual(len(set(conflict_ids.values())), 34)
        self.assertNotIn("User_12", set(conflict_ids.values()))


@unittest.skipUnless(
    FFMPEG
    and FFPROBE
    and importlib.util.find_spec("cv2") is not None
    and _has_moviepy_editor(),
    "ffmpeg, ffprobe, OpenCV, and moviepy (<2, with moviepy.editor) are required",
)
class TestBagOfLiesConvertCLI(unittest.TestCase):
    # (usernum, run, truth): User_5 x2, User_12 x2, User_21 x2, User_33 x1.
    ROWS = (
        ("5", "0", "1"),
        ("5", "1", "0"),
        ("12", "0", "1"),
        ("12", "1", "0"),
        ("21", "0", "1"),
        ("21", "1", "0"),
        ("33", "0", "0"),
    )

    def _make_root(self, base: Path) -> Path:
        root = base / "bag"
        root.mkdir(parents=True)
        tiny_source = base / "tiny_source.mp4"
        make_tiny_video(tiny_source)
        lines = ["run,truth,usernum,video"]
        for usernum, run, truth in self.ROWS:
            relative = f"./Finalised/User_{usernum}/run_{run}/video.mp4"
            target = root / "Finalised" / f"User_{usernum}" / f"run_{run}" / "video.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tiny_source, target)
            lines.append(f"{run},{truth},{usernum},{relative}")
        (root / "Annotations.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return root

    def _convert(self, root: Path, out_name: str, *extra: str) -> tuple[subprocess.CompletedProcess[str], Path]:
        output_root = root.parent / out_name
        proc = run_cli(
            "convert",
            "bagoflies",
            "--dataset-root",
            str(root),
            "--output-root",
            str(output_root),
            *extra,
        )
        return proc, output_root

    def _ids_and_subjects(self, output_root: Path) -> tuple[set[str], set[str]]:
        payload = json.loads((output_root / "dataset.json").read_text(encoding="utf-8"))
        database = payload["database"]
        subjects = {item["annotations"]["subject_id"] for item in database.values()}
        return set(database.keys()), subjects

    def test_convert_cli_policy_matrix_on_real_csv_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_root(Path(tmp))
            default_ids = {
                "User_5_run_0",
                "User_5_run_1",
                "User_21_run_0",
                "User_21_run_1",
                "User_33_run_0",
            }
            default_subjects = {"User_5", "User_21", "User_33"}
            all_ids = default_ids | {"User_12_run_0", "User_12_run_1"}

            # Default: User_12 excluded, default protocol folds still generated.
            proc, output_root = self._convert(root, "out_default")
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            ids, subjects = self._ids_and_subjects(output_root)
            self.assertEqual(ids, default_ids)
            self.assertEqual(subjects, default_subjects)
            self.assertTrue((output_root / "split_report.json").is_file())
            report = json.loads((output_root / "split_report.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(report["folds"]), ["fold1", "fold2", "fold3"])
            for fold_path in sorted(output_root.glob("dataset_fold*.json")):
                fold_payload = json.loads(fold_path.read_text(encoding="utf-8"))
                self.assertFalse(
                    any(video_id.startswith("User_12_") for video_id in fold_payload["database"]),
                    msg=fold_path.name,
                )
            for fold in report["folds"].values():
                self.assertNotIn("User_12", fold["validation_subjects"])

            # Explicit opt-in restores User_12 and the legacy 7-sample / 4-subject counts.
            proc, output_root = self._convert(root, "out_include", "--include-user12", "--skip-splits")
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            ids, subjects = self._ids_and_subjects(output_root)
            self.assertEqual(ids, all_ids)
            self.assertEqual(subjects, {"User_5", "User_12", "User_21", "User_33"})

            # Default exclusion plus an additional explicit exclusion.
            proc, output_root = self._convert(root, "out_extra", "--exclude-subject", "5", "--skip-splits")
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            ids, subjects = self._ids_and_subjects(output_root)
            self.assertEqual(ids, {"User_21_run_0", "User_21_run_1", "User_33_run_0"})
            self.assertEqual(subjects, {"User_21", "User_33"})

            # Conflict: explicit exclusion of 12 wins over --include-user12.
            proc, output_root = self._convert(
                root,
                "out_conflict",
                "--include-user12",
                "--exclude-subject",
                "12",
                "--skip-splits",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            ids, subjects = self._ids_and_subjects(output_root)
            self.assertEqual(ids, default_ids)
            self.assertEqual(subjects, default_subjects)

            # Include plus an unrelated explicit exclusion keeps User_12 but drops User_5.
            proc, output_root = self._convert(
                root,
                "out_include_exclude5",
                "--include-user12",
                "--exclude-subject",
                "User_5",
                "--skip-splits",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            ids, subjects = self._ids_and_subjects(output_root)
            self.assertEqual(
                ids,
                {
                    "User_12_run_0",
                    "User_12_run_1",
                    "User_21_run_0",
                    "User_21_run_1",
                    "User_33_run_0",
                },
            )
            self.assertEqual(subjects, {"User_12", "User_21", "User_33"})

            # Unknown explicit subject is rejected regardless of opt-in.
            for extra in (["--exclude-subject", "99"], ["--include-user12", "--exclude-subject", "99"]):
                with self.subTest(extra=extra):
                    out_name = "out_unknown_include" if "--include-user12" in extra else "out_unknown"
                    proc, output_root = self._convert(root, out_name, *extra, "--skip-splits")
                    self.assertEqual(proc.returncode, 1)
                    self.assertIn(
                        "--exclude-subject not found in Annotations.csv: User_99",
                        proc.stderr,
                    )
                    self.assertFalse((output_root / "dataset.json").exists())


if __name__ == "__main__":
    unittest.main()
