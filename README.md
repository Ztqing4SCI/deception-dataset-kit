# deception-dataset-kit

Standalone CLI toolkit for downloading, converting, and splitting deception
detection benchmark datasets into a unified multimodal crop layout.

Training, evaluation, experiment orchestration, and model implementations do not
belong in this repository.

## Supported Datasets

| Dataset | Download | Convert | Split |
| --- | --- | --- | --- |
| Real-life Trial | Prepare manually | `python . convert reallife` | `python . split reallife` |
| DOLOS | `python . download dolos` | `python . convert dolos` | `python . split dolos` |
| MU3D | Prepare manually | `python . convert mu3d` | `python . split mu3d` |
| Box of Lies | `python . download boxoflies` | `python . convert boxoflies` | `python . split boxoflies` |
| Bag-of-Lies | Prepare manually | `python . convert bagoflies` | `python . split bagoflies` |

## Quick Start

Use Python 3.10+ and install the Python dependencies:

```bash
pip install -r requirements.txt
```

`pip install -r requirements.txt` installs the core splitting and media
conversion stack. Extra tools are installed separately, only for the workflows
that need them:

- **YouTube downloads** (`download dolos`, `download boxoflies`) require
  `yt-dlp` plus the system binaries `ffmpeg` and `ffprobe` on `PATH`. `yt-dlp`
  is listed in `requirements.txt`; install `ffmpeg` and `ffprobe` separately
  with your operating system's package manager.
- **Face extraction** (`--extract-faces`) requires `tflite-runtime` on a
  supported platform. Because wheels are not available for every Python or
  hardware combination (for example Python 3.12+ or Apple Silicon), it is not
  part of the default install; install it separately (for example
  `pip install tflite-runtime`) only when you enable face extraction on a
  supported platform.

The toolkit exposes a single CLI entry point with the form
`python . <action> <dataset> [options]`, where `<action>` is `download`,
`convert`, or `split`. Run it from inside this repository:

```bash
python . convert dolos --dataset-root /path/to/DOLOS --output-root /path/to/DOLOS-crop
```

Or invoke it directly from another project directory without installing it:

```bash
python /path/to/deception-dataset-kit <action> <dataset> [options]
python /path/to/deception-dataset-kit convert reallife --dataset-root /path/to/Real-life --output-root /path/to/Real-life-crop
```

Inspect any command or dataset with `--help`:

```bash
python . --help
python . convert dolos --help
python . split bagoflies --help
```

## Unified Output Layout

Every conversion writes the same multimodal crop layout under `--output-root`:

```text
<output-root>/
  visual/
    frames/<video_id>/
      000001.jpg
      n_frames
    faces/<video_id>/          # only with --extract-faces
  audio/
    waveforms/<video_id>.wav
    spectrograms/<video_id>.png  # only with --extract-spectrograms
  dataset.json
  dataset_fold1.json
  dataset_fold2.json
  ...
  split_report.json
```

## Conversion Options & Dataset-Specific Notes

### Common Conversion Options

All `convert` subcommands accept:

- `--dataset-root`: source dataset root.
- `--output-root`: generated crop-layout dataset root.
- `--overwrite`: regenerate existing media outputs.
- `--extract-faces`: write MTCNN-aligned `224x224` faces under `visual/faces/`.
- `--extract-spectrograms`: write spectrogram PNG files under `audio/spectrograms/`.
- `--skip-splits`: write only the annotation JSON and do not generate fold files.
- `--json-name`: annotation filename used with `--skip-splits`.

Dataset-specific split strategies:

- `reallife`: `--split-strategy stratified|subject` (default `stratified`).
- `dolos`: `--split-strategy protocol|stratified|subject` (default `protocol`, accepts both `train_foldN.csv`/`test_foldN.csv` and `trainN.csv`/`testN.csv`; see `--dataset-root` and `--protocol-dir` below).
- `mu3d`: stratified random folds (`--num-folds` defaults to 5, `--seed` to 42).
- `boxoflies`: stratified random folds (`--num-folds` defaults to 5, `--seed` to 42).
- `bagoflies`: `--split-strategy protocol|subject|stratified` (default `protocol`: official Set B 3-fold subject split of 12/12/11 subjects). `User_12` is excluded by default per the official license; `--exclude-subject` adds further exclusions and `--include-user12` is an explicit opt-in for legacy reference reproduction or approved special research (see below).

### DOLOS Protocol Resolution

`python . split dolos` uses the official protocol strategy by default. When
`--protocol-dir` is omitted, it uses `<dataset-root>/Training_Protocols` if
`--dataset-root` is given; otherwise it looks for `Training_Protocols/` next to
`--dataset-json` and, for a `*-crop` output directory (for example
`DOLOS-crop/dataset.json`), in the sibling source directory
(`DOLOS/Training_Protocols`). `--protocol-dir` always takes precedence.

### Bag-of-Lies License Restriction (`User_12`)

The official Bag-of-Lies license forbids using subject `User_12` in any publication
or derived work. `python . convert bagoflies` therefore excludes `User_12` by
default: a full conversion of the released `Annotations.csv` yields 315 clips from
34 subjects instead of the 325 clips / 35 subjects present in the raw annotations.
If a dataset root contains only `User_12` samples, the default conversion fails
with an all-samples-excluded error instead of producing an empty dataset.

- `--exclude-subject SUBJECT`: add further exclusions, accepting a usernum (`5`) or
  subject id (`User_5`); repeatable or comma-separated. Unknown subjects are rejected.
  Explicit exclusions always take precedence.
- `--include-user12`: explicitly re-include `User_12`. This flag is only for
  reproducing legacy reference outputs (which included `User_12`) or for specially
  approved research; the caller is responsible for license compliance. Passing
  `--include-user12` together with `--exclude-subject 12` (or `User_12`) keeps
  `User_12` excluded, because the explicit exclusion wins.

`python . split bagoflies` only reads an existing `dataset.json`; it neither
re-applies the exclusion nor adds `User_12` back.

### Box of Lies Direct Full-Video Conversion

When no manifest exists at `<dataset-root>/boxoflies_segments.json` (or at `--manifest`),
`python . convert boxoflies` falls back to cutting full videos directly from
`<dataset-root>/videos` (or `--video-root`). Downloaded full videos are named
`<youtube_id>.mp4`, while EAF `MEDIA_DESCRIPTOR` entries carry YouTube playlist
titles, so the fallback resolves titles through a title -> YouTube ID map. The
title map is resolved in three layers; later layers override entries from
earlier ones:

1. `<dataset-root>/boxoflies_video_sources.json`: written automatically by
   `python . download boxoflies`. When the download command runs again against
   an existing manifest (without `--refresh-manifest`), it reuses that manifest
   instead of rebuilding it from the annotations and playlist, and backfills
   `boxoflies_video_sources.json` from the manifest's stored
   `source_media_name` -> `source_youtube_id` pairs.
2. `<video-root>/boxoflies_video_sources.json`: read when present under
   `--video-root` (or the default `<dataset-root>/videos`). Entries here
   override the dataset-root layer; a path already loaded as the dataset-root
   layer is not loaded twice.
3. `--video-map <json>`: optional user-supplied map layered on top, so its
   entries override both persisted files. If it names a file already loaded
   from a persisted location, that file moves to the top layer rather than
   being loaded twice.

A video map can be a flat JSON object (`{"<EAF media title>": "<YouTube ID or video path>"}`),
a `boxoflies_video_sources.json`, or a `boxoflies_segments.json` manifest.
Relative video paths are resolved from the directory of the mapping file that
contains them. Titles that cannot be resolved are reported together with these
remedies. Fallback clips use the same 25 fps libx264 normalization as clips cut
by the downloader.

### Generate Folds for Existing Annotations

```bash
python . split reallife \
  --split-strategy subject \
  --dataset-json /path/to/Real-life-crop/dataset.json \
  --output-dir /path/to/Real-life-crop \
  --num-folds 5 \
  --seed 42
```

For DOLOS official protocol folds, pass the source dataset root (or an explicit
protocol directory):

```bash
python . split dolos \
  --dataset-root /path/to/DOLOS \
  --dataset-json /path/to/DOLOS-crop/dataset.json \
  --output-dir /path/to/DOLOS-crop
```

Equivalent explicit form:

```bash
python . split dolos \
  --split-strategy protocol \
  --protocol-dir /path/to/DOLOS/Training_Protocols \
  --dataset-json /path/to/DOLOS-crop/dataset.json \
  --output-dir /path/to/DOLOS-crop
```

### Data Availability & License Notice

This repository provides preprocessing and split-generation tools only. It does
not distribute raw videos, annotations, or other source dataset files. Request
each dataset from its original authors and follow that dataset's license;
dataset-specific restrictions apply in addition to the toolkit's MIT license
(see [License](#license)).

## Repository Layout & Development Checks

```text
deception-dataset-kit/
  README.md
  LICENSE                  # Project MIT license
  requirements.txt
  .gitignore
  __main__.py              # Single CLI entry point (`python . ...`)
  core/
    args.py                # Shared CLI argument builders
    schema.py              # Sample model, layout constants, and dataset JSON I/O
    splits.py              # Dataset-agnostic StratifiedKFold / StratifiedGroupKFold engine
    xlsx.py                # Stdlib-only .xlsx reader
    media/
      ffmpeg.py            # yt-dlp / ffmpeg / ffprobe helpers and clip cutting
      frames.py            # Video frame extraction
      faces.py             # MTCNN face alignment extraction
      audio.py             # WAV and AV spectrogram extraction
      pipeline.py          # Shared single-sample and batch conversion pipeline
  datasets/
    registry.py            # Central dataset registry
    mu3d.py                # MU3D convert + split
    bagoflies.py           # Bag-of-Lies convert (User_12 excluded by default) + official Set B / subject / stratified splits
    reallife/
      __init__.py          # Real-life Trial convert + split (`datasets.reallife`)
      identity.json        # Static video-to-subject identity map
    dolos/
      download.py          # DOLOS download and clip cutting
      convert.py           # DOLOS metadata matching and conversion
      split.py             # DOLOS protocol CSV / subject / stratified splits
    boxoflies/
      eaf.py               # ELAN .eaf parsing and speaker inference
      manifest.py          # Segment model and manifest JSON I/O
      video_map.py         # Persisted / user-supplied title -> YouTube ID maps
      download.py          # Playlist matching, download, and clip cutting
      convert.py           # Manifest or direct full-video conversion
      split.py             # Box of Lies split strategy
  vendor/
    face_alignment_mtcnn/  # Vendored MTCNN implementation and original license (LICENSE)
  tests/
    __init__.py
    test_ddkit.py          # Self-contained stdlib unit & CLI tests
    test_bagoflies_policy.py  # Bag-of-Lies User_12 exclusion policy, help, and conversion CLI regressions
    test_ddkit_regressions.py # Box of Lies fallback/title-map and DOLOS diagnostics/protocol-split regressions
```

Run the development checks with Python 3.10+:

```bash
python -m compileall -q core datasets vendor tests __main__.py
python -m unittest discover -s tests
python . --help
```

Tests that depend on the real Bag-of-Lies annotations run only when
`BAG_OF_LIES_ROOT` points to a directory containing `Annotations.csv`; otherwise
they are skipped. Tests that need `ffmpeg`/`ffprobe` or the optional media
packages (`cv2`, and `moviepy<2` with its `moviepy.editor` module) are skipped
automatically when those dependencies are unavailable.

## References & Acknowledgments

- MTCNN face alignment is provided by the vendored implementation under
  `vendor/face_alignment_mtcnn/`, which retains its original license in
  `vendor/face_alignment_mtcnn/LICENSE`.
- The Real-life Trial video-to-subject identity map in
  `datasets/reallife/identity.json` comes from the upstream GenLie mapping;
  `identity.json` records the source as
  <https://github.com/AliasDictusZ1/GenLie/blob/main/config/real_life.py>.
- Thanks to the authors of the five benchmark datasets below.

<details><summary>Dataset BibTeX</summary>

```bibtex
@inproceedings{perez2015deception,
  title     = {Deception Detection using Real-life Trial Data},
  author    = {P{\'e}rez-Rosas, Ver{\'o}nica and Abouelenien, Mohamed and Mihalcea, Rada and Burzo, Mihai},
  booktitle = {Proceedings of the 2015 ACM on International Conference on Multimodal Interaction (ICMI)},
  pages     = {59--66},
  year      = {2015},
  doi       = {10.1145/2818346.2820758}
}

@inproceedings{guo2023dolos,
  title     = {Audio-Visual Deception Detection: DOLOS Dataset and Parameter-Efficient Crossmodal Learning},
  author    = {Guo, Xiaobao and Selvaraj, Nithish Muthuchamy and Yu, Zitong and Kong, Adams Wai-Kin and Shen, Bingquan and Kot, Alex},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {22135--22145},
  year      = {2023}
}

@article{lloyd2019mu3d,
  title   = {Miami University deception detection database},
  author  = {Lloyd, E. Paige and Deska, Jason C. and Hugenberg, Kurt and McConnell, Allen R. and Humphrey, Brandon T. and Kunstman, Jonathan W.},
  journal = {Behavior Research Methods},
  volume  = {51},
  pages   = {429--439},
  year    = {2019},
  doi     = {10.3758/s13428-018-1061-4}
}

@inproceedings{soldner2019box,
  title     = {Box of Lies: Multimodal Deception Detection in Dialogues},
  author    = {Soldner, Felix and P{\'e}rez-Rosas, Ver{\'o}nica and Mihalcea, Rada},
  booktitle = {Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)},
  pages     = {1768--1777},
  year      = {2019},
  doi       = {10.18653/v1/N19-1175}
}

@inproceedings{gupta2019bagoflies,
  title     = {Bag-of-Lies: A Multimodal Dataset for Deception Detection},
  author    = {Gupta, Viresh and Agarwal, Mohit and Arora, Manik and Chakraborty, Tanmoy and Singh, Richa and Vatsa, Mayank},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  pages     = {83--90},
  year      = {2019},
  doi       = {10.1109/CVPRW.2019.00016}
}
```

</details>

## License

The project is released under the MIT License; see [LICENSE](LICENSE) for the
full text.

The MIT License covers this repository's own code and documentation. Third-party
components retain their own licenses and terms: the vendored MTCNN
implementation under `vendor/face_alignment_mtcnn/` remains under its original
license in `vendor/face_alignment_mtcnn/LICENSE`. Dataset files, annotations,
and source media are not distributed by this repository and are not covered by
the MIT License; their use remains subject to the terms set by their original
authors, including the Bag-of-Lies restriction on `User_12` described above.
