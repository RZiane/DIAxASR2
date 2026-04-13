"""DIAxASR v2 — Diarisation + ASR pipeline library."""

from .asr import ASRBackend, FasterWhisperBackend, WhisperHFBackend, load_asr_model
from .audio import convert_audio_dir_to_wav
from .dataset import build_dataset_from_eaf_dir, transcribe_tsv_dir
from .diarization import load_diarization_pipeline, run_diarization_on_dir
from .formats import (
    convert_eaf_dir_to_textgrid,
    convert_textgrid_dir_to_eaf,
    eaf_to_textgrid,
    textgrid_to_eaf,
    update_eaf_from_tsv_dir,
)
from .pipeline import run_pipeline

__all__ = [
    "ASRBackend",
    "FasterWhisperBackend",
    "WhisperHFBackend",
    "load_asr_model",
    "convert_audio_dir_to_wav",
    "build_dataset_from_eaf_dir",
    "transcribe_tsv_dir",
    "load_diarization_pipeline",
    "run_diarization_on_dir",
    "eaf_to_textgrid",
    "textgrid_to_eaf",
    "convert_eaf_dir_to_textgrid",
    "convert_textgrid_dir_to_eaf",
    "update_eaf_from_tsv_dir",
    "run_pipeline",
]
