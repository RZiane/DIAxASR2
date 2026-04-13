"""Audio conversion utilities."""

import os
import shutil
import subprocess
import tempfile

from pydub import AudioSegment


SUPPORTED_FORMATS = (".mp3", ".m4a", ".flac", ".aac", ".ogg", ".wma", ".wav")


def convert_to_mono_wav(src: str, dst: str) -> None:
    """Convert any audio file to mono 16kHz WAV using pydub."""
    audio = AudioSegment.from_file(src)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(dst, format="wav")


def convert_audio_dir_to_wav(input_dir: str, output_dir: str) -> str:
    """
    Convert all audio files in *input_dir* to mono 16kHz WAV files in *output_dir*.

    WAV files that are already mono/16kHz are copied as-is.
    Returns *output_dir*.
    """
    os.makedirs(output_dir, exist_ok=True)
    converted = 0

    for filename in sorted(os.listdir(input_dir)):
        base, ext = os.path.splitext(filename)
        ext = ext.lower()
        if ext not in SUPPORTED_FORMATS:
            continue

        src = os.path.join(input_dir, filename)
        dst = os.path.join(output_dir, f"{base}.wav")

        try:
            convert_to_mono_wav(src, dst)
            converted += 1
        except Exception as exc:
            print(f"[audio] Erreur de conversion pour {filename} : {exc}")

    print(f"[audio] {converted} fichier(s) convertis dans {output_dir}.")
    return output_dir


def ensure_mono_wav(src: str) -> str:
    """
    Ensure *src* is a mono 16kHz WAV.

    Returns a temp file path if conversion was needed (caller must delete it),
    or *src* unchanged if it is already compatible.
    """
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=channels,sample_rate",
             "-of", "csv=p=0", src],
            capture_output=True, text=True, check=True
        )
        channels, sample_rate = result.stdout.strip().split(",")
        if int(channels) == 1 and int(sample_rate) == 16000:
            return src
    except Exception:
        pass

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    subprocess.run(
        ["ffmpeg", "-y", "-i", src,
         "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", tmp_path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return tmp_path


def remove_dir(path: str) -> None:
    if os.path.exists(path):
        shutil.rmtree(path)
        print(f"[audio] Dossier supprimé : {path}")
