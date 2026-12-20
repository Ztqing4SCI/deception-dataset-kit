"""Audio waveform extraction and AV spectrogram rendering (lazy-loading audio libs)."""

from __future__ import annotations

from pathlib import Path


AV_SPECTROGRAM_SAMPLE_RATE = 16000
AV_SPECTROGRAM_N_FFT = 512
AV_SPECTROGRAM_HOP_LENGTH = 1024
AV_SPECTROGRAM_OUTPUT_SHAPE = (480, 640)


def extract_audio_wav(media_path: Path, output_path: Path, overwrite: bool) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        if not overwrite:
            return True
        output_path.unlink()

    from moviepy.editor import AudioFileClip

    audio = None
    try:
        audio = AudioFileClip(str(media_path))
        audio.write_audiofile(str(output_path), logger=None)
    except Exception as exc:
        raise RuntimeError(f"Could not extract wav audio from media file: {media_path}") from exc
    finally:
        if audio is not None:
            audio.close()
    return False


def _write_av_data_spectrogram_png(audio_path: Path, output_path: Path) -> None:
    import librosa
    import librosa.display
    import matplotlib
    import numpy as np
    from skimage import io as skimage_io
    from skimage.transform import resize as skimage_resize
    from skimage.util import img_as_ubyte

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    y, sr = librosa.load(str(audio_path), sr=AV_SPECTROGRAM_SAMPLE_RATE)
    spectrogram = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=AV_SPECTROGRAM_N_FFT,
        hop_length=AV_SPECTROGRAM_HOP_LENGTH,
    )
    spectrogram = librosa.power_to_db(spectrogram, ref=np.max)

    librosa.display.specshow(spectrogram, fmax=sr)
    plt.axis("off")
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    plt.savefig(str(output_path), bbox_inches="tight", pad_inches=0)
    plt.close()

    image = skimage_io.imread(str(output_path))
    image = skimage_resize(image[:, :, 0:3], AV_SPECTROGRAM_OUTPUT_SHAPE)
    image = img_as_ubyte(image)
    skimage_io.imsave(str(output_path), image)


def convert_audio(audio_path: Path, output_path: Path, overwrite: bool) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        if not overwrite:
            return True
        output_path.unlink()

    try:
        _write_av_data_spectrogram_png(audio_path, output_path)
    except Exception as exc:
        raise RuntimeError(f"Could not convert audio to spectrogram PNG: {audio_path}") from exc
    return False
