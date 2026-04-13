"""High-level DIAxASR pipeline orchestration."""

from __future__ import annotations

import gc
import os

import torch

from .audio import convert_audio_dir_to_wav, remove_dir
from .diarization import load_diarization_pipeline, run_diarization_on_dir
from .asr import load_asr_model
from .dataset import build_dataset_from_eaf_dir, transcribe_tsv_dir
from .formats import (
    convert_textgrid_dir_to_eaf,
    convert_eaf_dir_to_textgrid,
    update_eaf_from_tsv_dir,
)


def run_pipeline(
    wav_dir: str,
    output_dir: str,
    mode: str,
    hf_token: str,
    asr_model_id: str,
    language: str,
    device: str,
    segmentation_model_id: str = None,
    input_dir: str = None,
    output_format: str = "tsv",
    faster: bool = False,
    keep_temp_audio: bool = False,
) -> str:
    """
    Run the DIAxASR pipeline.

    Args:
        wav_dir:                Directory of source audio files (any format).
        output_dir:             Base output directory.
        mode:                   ``"diarize"``, ``"transcribe"``, or ``"pipeline"``.
        hf_token:               HuggingFace token for pyannote.
        asr_model_id:           Whisper model ID (HF Hub or local path).
        language:               ISO language code for ASR (e.g. ``"fr"``).
        device:                 ``"cpu"`` or ``"cuda"``.
        segmentation_model_id:  Optional custom pyannote segmentation model.
        input_dir:              Directory of EAF or TextGrid files (for transcription mode).
        output_format:          ``"tsv"``, ``"eaf"``, or ``"textgrid"``.
        faster:                 Use faster-whisper instead of transformers Whisper.
        keep_temp_audio:        Keep the converted WAV temp directory.

    Returns:
        A summary string.
    """
    torch.cuda.empty_cache()
    gc.collect()

    tmp_wav_dir = os.path.join(output_dir, "_temp_wavs")
    wav_dir_to_use = convert_audio_dir_to_wav(wav_dir, tmp_wav_dir)

    eaf_dir_for_asr = None
    temp_eaf_dir = None

    try:
        # ------------------------------------------------------------------
        # Diarisation
        # ------------------------------------------------------------------
        if mode in ("diarize", "pipeline"):
            diar_format = "eaf" if output_format == "textgrid" else output_format
            diar_pipeline = load_diarization_pipeline(hf_token, device, segmentation_model_id)
            run_diarization_on_dir(wav_dir_to_use, output_dir, diar_pipeline, diar_format)
            if mode == "pipeline":
                eaf_dir_for_asr = os.path.join(output_dir, "eaf")

        # ------------------------------------------------------------------
        # Resolve EAF input for transcription
        # ------------------------------------------------------------------
        if mode == "transcribe" or (mode == "pipeline" and input_dir):
            if not input_dir:
                raise ValueError("--input-dir est requis pour la transcription.")
            entries = [f for f in os.listdir(input_dir) if not f.startswith(".")]
            if all(f.lower().endswith(".eaf") for f in entries):
                eaf_dir_for_asr = input_dir
            elif all(f.lower().endswith(".textgrid") for f in entries):
                temp_eaf_dir = os.path.join(output_dir, "_temp_eaf_from_textgrid")
                convert_textgrid_dir_to_eaf(input_dir, temp_eaf_dir)
                eaf_dir_for_asr = temp_eaf_dir
            else:
                raise ValueError("--input-dir doit contenir uniquement des .eaf ou des .TextGrid")

        # ------------------------------------------------------------------
        # Build segment TSV dataset
        # ------------------------------------------------------------------
        tsv_dir = None
        if mode == "transcribe" or (mode == "pipeline" and eaf_dir_for_asr):
            tsv_dir = build_dataset_from_eaf_dir(eaf_dir_for_asr, wav_dir_to_use, output_dir)
        elif mode == "pipeline" and not eaf_dir_for_asr:
            eaf_dir_for_asr = os.path.join(output_dir, "eaf")
            if not os.path.exists(eaf_dir_for_asr):
                raise FileNotFoundError(f"Dossier EAF non trouvé : {eaf_dir_for_asr}")
            tsv_dir = build_dataset_from_eaf_dir(eaf_dir_for_asr, wav_dir_to_use, output_dir)
        else:
            tsv_dir = os.path.join(output_dir, "tsv")

        # ------------------------------------------------------------------
        # ASR transcription
        # ------------------------------------------------------------------
        if mode in ("transcribe", "pipeline"):
            if not os.path.exists(tsv_dir):
                raise FileNotFoundError(f"Dossier TSV introuvable : {tsv_dir}")

            backend = load_asr_model(asr_model_id, device, faster=faster)
            transcribed_dir = os.path.join(output_dir, "tsv_transcribed")
            transcribe_tsv_dir(tsv_dir, backend, language, transcribed_dir)

            if output_format in ("eaf", "textgrid"):
                eaf_updated_dir = os.path.join(output_dir, "eaf_updated")
                update_eaf_from_tsv_dir(eaf_dir_for_asr, transcribed_dir, eaf_updated_dir)

        # ------------------------------------------------------------------
        # EAF → TextGrid (optional)
        # ------------------------------------------------------------------
        if output_format == "textgrid":
            src_eaf_dir = (
                os.path.join(output_dir, "eaf_updated")
                if mode in ("transcribe", "pipeline")
                else os.path.join(output_dir, "eaf")
            )
            convert_eaf_dir_to_textgrid(src_eaf_dir, os.path.join(output_dir, "textgrid_updated"))

    finally:
        if not keep_temp_audio:
            remove_dir(tmp_wav_dir)

    return f"Pipeline terminé. Résultats dans : {output_dir}"
