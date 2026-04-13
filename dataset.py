"""EAF-to-TSV dataset building and segment-level ASR transcription."""

from __future__ import annotations

import os
import tempfile
import subprocess

import pandas as pd
import pympi
from pydub import AudioSegment

from .asr import ASRBackend


# ---------------------------------------------------------------------------
# Dataset building from EAF annotations
# ---------------------------------------------------------------------------

MAX_SEGMENT_DURATION_S = 30.0


def build_dataset_from_eaf_dir(
    eaf_dir: str,
    wav_dir: str,
    output_dir: str,
) -> str:
    """
    Extract annotated audio segments from EAF files and build per-source TSV files.

    For each .eaf in *eaf_dir* the matching .wav in *wav_dir* is used.
    Segments > 30 s or wrapped in ``[...]`` are skipped.

    Returns:
        Path to ``<output_dir>/tsv/`` where the TSV files were written.
    """
    tsv_dir = os.path.join(output_dir, "tsv")
    wav_out_dir = os.path.join(output_dir, "wav")
    os.makedirs(tsv_dir, exist_ok=True)
    os.makedirs(wav_out_dir, exist_ok=True)

    skipped = 0
    all_rows: list[dict] = []

    for eaf_name in sorted(os.listdir(eaf_dir)):
        if not eaf_name.endswith(".eaf"):
            continue
        base = eaf_name[:-4]
        eaf_path = os.path.join(eaf_dir, eaf_name)
        wav_path = os.path.join(wav_dir, f"{base}.wav")

        if not os.path.exists(wav_path):
            print(f"[dataset] WAV manquant pour {base}, ignoré.")
            continue

        print(f"[dataset] Traitement : {base}")
        tmp_wav = _ensure_16k_mono(wav_path)
        try:
            audio = AudioSegment.from_file(tmp_wav, format="wav")
        except Exception as exc:
            print(f"[dataset] Erreur chargement audio {tmp_wav} : {exc}")
            _maybe_remove(tmp_wav, wav_path)
            continue

        eaf = pympi.Elan.Eaf(eaf_path)
        rows = _extract_segments(eaf, audio, base, wav_out_dir)
        skipped += rows["skipped"]
        all_rows.extend(rows["data"])

        _maybe_remove(tmp_wav, wav_path)

    # Write one TSV per source file
    df = pd.DataFrame(all_rows, columns=["audio", "text", "timecodes", "speaker", "source"])
    for source in df["source"].unique():
        part = df[df["source"] == source].drop(columns=["source"])
        out_path = os.path.join(tsv_dir, f"{source}.tsv")
        part.to_csv(out_path, sep="\t", index=False)
        print(f"[dataset] TSV généré : {out_path}")

    print(f"[dataset] Segments ignorés : {skipped}")
    return tsv_dir


def _extract_segments(
    eaf: pympi.Elan.Eaf,
    audio: AudioSegment,
    base: str,
    wav_out_dir: str,
) -> dict:
    data = []
    skipped = 0

    for tier in eaf.tiers:
        if "_extra" in tier:
            continue
        for start_ms, end_ms, value in eaf.get_annotation_data_for_tier(tier):
            duration_s = (end_ms - start_ms) / 1000.0
            value = (value or "").strip()

            if duration_s > MAX_SEGMENT_DURATION_S or (value.startswith("[") and value.endswith("]")):
                skipped += 1
                continue

            extract = audio[start_ms:end_ms]
            if len(extract) == 0 or extract.frame_count() == 0:
                skipped += 1
                continue

            seg_path = os.path.join(wav_out_dir, f"{base}_{tier}_{start_ms}_{end_ms}.wav")
            try:
                extract.export(seg_path, format="wav")
            except Exception as exc:
                print(f"[dataset] Export échoué {seg_path} : {exc}")
                skipped += 1
                continue

            data.append({
                "audio": seg_path,
                "text": value,
                "timecodes": f"[{start_ms}, {end_ms}]",
                "speaker": tier,
                "source": base,
            })

    return {"data": data, "skipped": skipped}


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def transcribe_tsv_dir(
    tsv_dir: str,
    backend: ASRBackend,
    language: str,
    output_dir: str,
) -> str:
    """
    Run ASR on every audio segment listed in the TSV files under *tsv_dir*.

    Writes transcribed TSV files to *output_dir*.

    Returns:
        *output_dir*
    """
    os.makedirs(output_dir, exist_ok=True)

    for tsv_name in sorted(os.listdir(tsv_dir)):
        if not tsv_name.endswith(".tsv"):
            continue
        base = tsv_name[:-4]
        df = pd.read_csv(os.path.join(tsv_dir, tsv_name), sep="\t", dtype={"text": str})
        df["text"] = df["text"].fillna("")

        transcriptions = []
        for _, row in df.iterrows():
            text = backend.transcribe(row["audio"], language)
            transcriptions.append(text)

        df["text"] = transcriptions
        out_path = os.path.join(output_dir, f"{base}.tsv")
        df.to_csv(out_path, sep="\t", index=False)
        print(f"[dataset] Transcription enregistrée : {out_path}")

    return output_dir


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_16k_mono(wav_path: str) -> str:
    """Return a temp 16 kHz mono WAV converted via ffmpeg, or *wav_path* as-is."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", wav_path,
             "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", tmp_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        print(f"[dataset] Erreur ffmpeg pour {wav_path} : {exc}")
        os.remove(tmp_path)
        return wav_path
    return tmp_path


def _maybe_remove(path: str, original: str) -> None:
    if path != original and os.path.exists(path):
        os.remove(path)
