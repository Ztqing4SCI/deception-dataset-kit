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
    bagoflies.py           # Bag-of-Lies convert + official Set B / subject / stratified splits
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
- `dolos`: `--split-strategy protocol|stratified|subject` (default `protocol`, accepts both `train_foldN.csv`/`test_foldN.csv` and `trainN.csv`/`testN.csv`).
- `bagoflies`: `--split-strategy protocol|subject|stratified` (default `protocol`: official Set B 3-fold subject split of 12/12/11 subjects) plus repeatable `--exclude-subject` (pass `--exclude-subject 12` to exclude `User_12` per the official license).

## Generate Folds for Existing Annotations

```bash
python . split reallife \
  --split-strategy subject \
  --dataset-json /path/to/Real-life-crop/dataset.json \
  --output-dir /path/to/Real-life-crop \
  --num-folds 5 \
  --seed 42
```

For DOLOS official protocol folds:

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
