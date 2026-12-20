# deception-dataset-kit

Standalone CLI toolkit for downloading, converting, and splitting deception
detection benchmark datasets into a unified multimodal crop layout.

Training, evaluation, experiment orchestration, and model implementations do not
belong in this repository.

## Environment

Use Python 3.10+ (for example, `conda activate dd-py310`) and install the
dependencies you need:

```bash
pip install -r requirements.txt
```

Download commands require `yt-dlp`, `ffmpeg`, and `ffprobe`. Face extraction
(`--extract-faces`) requires `tflite-runtime`.

## Layout

```text
deception-dataset-kit/
  README.md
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
    face_alignment_mtcnn/  # Vendored MTCNN implementation and license
  tests/
    test_ddkit.py          # Self-contained stdlib unit & CLI tests
```

## Unified CLI

Run from inside this repository with `python . <download|convert|split> <dataset> [options]`,
or invoke it directly from another project directory without installing:

```bash
python /path/to/deception-dataset-kit <download|convert|split> <dataset> [options]
```

| Dataset | Download | Convert | Split |
| --- | --- | --- | --- |
| Real-life Trial | Prepare manually | `python . convert reallife` | `python . split reallife` |
| DOLOS | `python . download dolos` | `python . convert dolos` | `python . split dolos` |
| MU3D | Prepare manually | `python . convert mu3d` | `python . split mu3d` |
| Box of Lies | `python . download boxoflies` | `python . convert boxoflies` | `python . split boxoflies` |
| Bag-of-Lies | Prepare manually | `python . convert bagoflies` | `python . split bagoflies` |

`python . split dolos` uses the official protocol strategy by default. When
`--protocol-dir` is omitted, it uses `<dataset-root>/Training_Protocols` if
`--dataset-root` is given; otherwise it looks for `Training_Protocols/` next to
`--dataset-json` and, for a `*-crop` output directory (for example
`DOLOS-crop/dataset.json`), in the sibling source directory
(`DOLOS/Training_Protocols`). `--protocol-dir` always takes precedence.

Inspect any command or dataset with `--help`:

```bash
python . --help
python . convert dolos --help
python . split bagoflies --help
```

## Common Conversion Options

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
- `bagoflies`: `--split-strategy protocol|subject|stratified` (default `protocol`: official Set B 3-fold subject split of 12/12/11 subjects). `User_12` is excluded by default per the official license; `--exclude-subject` adds further exclusions and `--include-user12` is an explicit opt-in for legacy reference reproduction or approved special research (see below).

## Bag-of-Lies License Restriction (`User_12`)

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

## Box of Lies Direct Full-Video Conversion

When no manifest exists at `<dataset-root>/boxoflies_segments.json` (or at `--manifest`),
`python . convert boxoflies` falls back to cutting full videos directly from
`<dataset-root>/videos` (or `--video-root`). Downloaded full videos are named
`<youtube_id>.mp4`, while EAF `MEDIA_DESCRIPTOR` entries carry YouTube playlist
titles, so the fallback resolves titles through a title -> YouTube ID map:

1. `--video-map <json>`: optional user-supplied map; its entries override the
   persisted metadata below.
2. `<dataset-root>/boxoflies_video_sources.json` (or the same file inside
   `--video-root`): written automatically by `python . download boxoflies`, and
   backfilled from an existing manifest when the download command runs again.

A video map can be a flat JSON object (`{"<EAF media title>": "<YouTube ID or video path>"}`),
a `boxoflies_video_sources.json`, or a `boxoflies_segments.json` manifest.
Relative video paths are resolved from the mapping file's directory. Titles
that cannot be resolved are reported together with these remedies. Fallback
clips use the same 25 fps libx264 normalization as clips cut by the downloader.

## Generate Folds for Existing Annotations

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

## Output Layout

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

## Development Checks

```bash
python -m compileall -q core datasets vendor tests __main__.py
python -m unittest discover -s tests
python . --help
```
