"""ASR backends with a unified interface.

Two backends are available:

* :class:`WhisperHFBackend`     — uses ``transformers`` (default)
* :class:`FasterWhisperBackend` — uses ``faster-whisper`` (activated via ``--faster``)

Use :func:`load_asr_model` as the single entry point.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ASRBackend(ABC):
    """Minimal interface shared by all ASR backends."""

    @abstractmethod
    def transcribe(self, audio_path: str, language: str) -> str:
        """Return the transcription of *audio_path* as a plain string."""


# ---------------------------------------------------------------------------
# faster-whisper backend
# ---------------------------------------------------------------------------

class FasterWhisperBackend(ASRBackend):
    """
    CTranslate2-based Whisper inference via the ``faster-whisper`` library.

    Much faster than the HuggingFace backend, especially on CPU with int8.
    """

    def __init__(self, model_id: str, device: str, compute_type: str = "int8"):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model_id, device=device, compute_type=compute_type)
        print(f"[asr] Faster-Whisper chargé : {model_id} sur {device} ({compute_type})")

    def transcribe(self, audio_path: str, language: str) -> str:
        segments, _ = self.model.transcribe(audio_path, language=language, beam_size=5)
        return "".join(seg.text for seg in segments).strip()


# ---------------------------------------------------------------------------
# HuggingFace transformers Whisper backend
# ---------------------------------------------------------------------------

class WhisperHFBackend(ASRBackend):
    """
    Standard HuggingFace ``transformers`` Whisper backend.

    Compatible with any ``openai/whisper-*`` checkpoint as well as fine-tuned
    models published on the Hub.
    """

    def __init__(self, model_id: str, device: str):
        from transformers import WhisperProcessor, WhisperForConditionalGeneration
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id).to(device)
        self.device = device
        print(f"[asr] Whisper (transformers) chargé : {model_id} sur {device}")

    def transcribe(self, audio_path: str, language: str) -> str:
        from pydub import AudioSegment

        audio = AudioSegment.from_file(audio_path)
        # Whisper needs at least 1 second of audio
        if len(audio) < 1000:
            audio += AudioSegment.silent(duration=1000 - len(audio), frame_rate=16000)

        samples = (
            np.array(
                audio.set_frame_rate(16000).set_sample_width(2).set_channels(1)
                     .get_array_of_samples()
            ).astype(np.float32) / 32768.0
        )

        # Whisper context window = 30 s = 480 000 samples @ 16 kHz
        if len(samples) < 480_000:
            padded = np.zeros(480_000, dtype=np.float32)
            padded[: len(samples)] = samples
        else:
            padded = samples[:480_000]

        forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language=language, task="transcribe"
        )
        input_features = self.processor(
            padded, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(self.device)

        predicted_ids = self.model.generate(
            input_features, forced_decoder_ids=forced_decoder_ids
        )
        return self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def load_asr_model(model_id: str, device: str, faster: bool = False) -> ASRBackend:
    """
    Load and return an ASR backend.

    Args:
        model_id: HuggingFace model ID or local path.
        device:   ``"cpu"`` or ``"cuda"``.
        faster:   If ``True``, use :class:`FasterWhisperBackend`;
                  otherwise use :class:`WhisperHFBackend`.
    """
    if faster:
        return FasterWhisperBackend(model_id, device)
    return WhisperHFBackend(model_id, device)
