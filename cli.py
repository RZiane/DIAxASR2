"""CLI entry point for DIAxASR v2."""

import argparse
import gc

import torch

from .pipeline import run_pipeline


def main() -> None:
    torch.cuda.empty_cache()
    gc.collect()

    parser = argparse.ArgumentParser(
        description="DIAxASR v2 — Pipeline diarisation + transcription ASR.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required
    parser.add_argument("--mode", required=True,
                        choices=["diarize", "transcribe", "pipeline"],
                        help="Mode d'exécution.")
    parser.add_argument("--wav-dir", required=True,
                        help="Dossier contenant les fichiers audio source.")
    parser.add_argument("--output-dir", required=True,
                        help="Dossier de sortie.")

    # Diarisation
    parser.add_argument("--hf-token",
                        help="Token HuggingFace pour pyannote.")
    parser.add_argument("--segmentation-model-id",
                        help="ID du modèle de segmentation pyannote custom (optionnel).")

    # ASR
    parser.add_argument("--asr-model-id", default="openai/whisper-large-v3-turbo",
                        help="ID du modèle Whisper (HF Hub ou chemin local).")
    parser.add_argument("--faster", action="store_true",
                        help="Utiliser faster-whisper (CTranslate2) au lieu de transformers.")
    parser.add_argument("--language",
                        help="Code langue ISO pour l'ASR (ex : fr, en, ht).")

    # Input / Output
    parser.add_argument("--input-dir",
                        help="Dossier EAF ou TextGrid en entrée (mode transcribe/pipeline).")
    parser.add_argument("--out-format", default="tsv",
                        choices=["tsv", "eaf", "textgrid"],
                        help="Format de sortie.")

    # Misc
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        help="Device pour l'inférence (défaut : cuda si disponible).")
    parser.add_argument("--keep-temp-audio", action="store_true",
                        help="Conserver les fichiers WAV temporaires.")

    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    msg = run_pipeline(
        wav_dir=args.wav_dir,
        output_dir=args.output_dir,
        mode=args.mode,
        hf_token=args.hf_token,
        asr_model_id=args.asr_model_id,
        language=args.language,
        device=device,
        segmentation_model_id=args.segmentation_model_id,
        input_dir=args.input_dir,
        output_format=args.out_format,
        faster=args.faster,
        keep_temp_audio=args.keep_temp_audio,
    )
    print(msg)


if __name__ == "__main__":
    main()
