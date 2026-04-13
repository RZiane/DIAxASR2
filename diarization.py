"""Speaker diarization using pyannote.audio."""

import os
import string

import pandas as pd
import torch
import pympi

from pyannote.audio import Pipeline
from pyannote.audio import Audio as PaAudio
from pydub import AudioSegment


def load_diarization_pipeline(hf_token: str, device: str, segmentation_model_id: str = None) -> Pipeline:
    """
    Load pyannote speaker-diarization-3.1 pipeline, optionally with a custom
    segmentation model fine-tuned via *diarizers*.
    """
    dev = torch.device(device)
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    ).to(dev)

    if segmentation_model_id:
        from diarizers import SegmentationModel
        model = SegmentationModel().from_pretrained(segmentation_model_id)
        model = model.to_pyannote_model()
        pipeline._segmentation.model = model.to(dev)
        print(f"[diarization] Modèle de segmentation custom : {segmentation_model_id}")
    else:
        segmentation_model_id = "pyannote/segmentation-3.0"

    print(f"[diarization] Pipeline chargé ({segmentation_model_id}) sur {device}")
    return pipeline


def run_diarization_on_dir(
    wav_dir: str,
    output_dir: str,
    pipeline: Pipeline,
    output_format: str = "tsv",
) -> str:
    """
    Diarise all WAV files in *wav_dir*.

    Args:
        wav_dir:       Directory containing .wav files.
        output_dir:    Base output directory.
        pipeline:      Loaded pyannote Pipeline.
        output_format: ``"eaf"`` or ``"tsv"``.

    Returns:
        Path to the sub-directory containing the output files.
    """
    assert output_format in ("eaf", "tsv"), "output_format must be 'eaf' or 'tsv'"

    io = PaAudio(mono="downmix", sample_rate=16000)
    out_subdir = os.path.join(output_dir, output_format)
    os.makedirs(out_subdir, exist_ok=True)

    for wav_file in sorted(os.listdir(wav_dir)):
        if not wav_file.endswith(".wav"):
            continue

        full_path = os.path.join(wav_dir, wav_file)
        basename = os.path.splitext(wav_file)[0]

        waveform, sample_rate = io(full_path)
        result = pipeline({"waveform": waveform, "sample_rate": sample_rate})

        speakers = list({spk for _, _, spk in result.itertracks(yield_label=True)})

        if output_format == "eaf":
            _write_eaf(result, full_path, basename, speakers, out_subdir)
        else:
            _write_tsv(result, full_path, basename, speakers, output_dir, out_subdir)

    return out_subdir


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _write_eaf(result, audio_path: str, basename: str, speakers: list, out_subdir: str) -> None:
    eaf = pympi.Elan.Eaf()
    eaf.add_linked_file(audio_path)
    for spk in speakers:
        eaf.add_tier(spk)

    for seg, _, spk in result.itertracks(yield_label=True):
        ts_begin = int(seg.start * 1000)
        ts_end = int(seg.end * 1000)
        if ts_begin < ts_end:
            eaf.add_annotation(spk or speakers[0], ts_begin, ts_end, "")

    out_path = os.path.join(out_subdir, f"{basename}.eaf")
    eaf.to_file(out_path)
    print(f"[diarization] EAF exporté : {out_path}")


def _write_tsv(result, audio_path: str, basename: str, speakers: list,
               base_output_dir: str, out_subdir: str) -> None:
    audio = AudioSegment.from_wav(audio_path)
    segment_dir = os.path.join(base_output_dir, f"{basename}_segments")
    os.makedirs(segment_dir, exist_ok=True)

    rows = []
    for seg, _, spk in result.itertracks(yield_label=True):
        ts_begin = int(seg.start * 1000)
        ts_end = int(seg.end * 1000)
        if ts_begin >= ts_end:
            continue

        spk = spk or speakers[0]
        extract = audio[ts_begin:ts_end]
        seg_path = os.path.join(segment_dir, f"{basename}_{spk}_{ts_begin}_{ts_end}.wav")
        extract.export(seg_path, format="wav")
        rows.append({"audio": seg_path, "text": "", "timecodes": f"[{ts_begin}, {ts_end}]", "speaker": spk})

    df = pd.DataFrame(rows)
    out_path = os.path.join(out_subdir, f"{basename}.tsv")
    df.to_csv(out_path, sep="\t", index=False)
    print(f"[diarization] TSV exporté : {out_path}")
