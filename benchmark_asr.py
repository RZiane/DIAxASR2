#!/usr/bin/env python3
"""
benchmark_asr.py — Compare WhisperHF (transformers) vs faster-whisper
sur CPU et CUDA, à partir d'un fichier EAF déjà diarisé.

Sorties :
  <output-dir>/segments_comparison.tsv   — transcriptions côte à côte par segment
  <output-dir>/timing_summary.tsv        — temps de chargement / inférence / RTF
  <output-dir>/wer_summary.tsv           — WER/CER si le EAF contient du texte de référence
                                           (nécessite : pip install jiwer)
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import tempfile

# Permet de lancer le script directement (python benchmark_asr.py ...)
# même sans avoir fait pip install -e .
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time

import pandas as pd
import pympi
import torch
from pydub import AudioSegment

from DIAxASR_v2.asr import load_asr_model


# ---------------------------------------------------------------------------
# Segment extraction
# ---------------------------------------------------------------------------

MAX_DURATION_S = 30.0


def extract_segments(eaf_path: str, wav_path: str, seg_dir: str) -> list[dict]:
    """
    Extraire les segments audio depuis un EAF diarisé.

    Retourne une liste de dicts :
      audio, speaker, timecodes, duration_s, ref_text
    """
    os.makedirs(seg_dir, exist_ok=True)

    # Conversion WAV → mono 16 kHz via ffmpeg
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    tmp.close()
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", wav_path,
             "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", tmp_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        audio = AudioSegment.from_file(tmp_path, format="wav")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    eaf = pympi.Elan.Eaf(eaf_path)
    segments = []

    for tier in eaf.tiers:
        if "_extra" in tier:
            continue
        for start_ms, end_ms, value in eaf.get_annotation_data_for_tier(tier):
            duration_s = (end_ms - start_ms) / 1000.0
            if duration_s > MAX_DURATION_S or duration_s <= 0:
                continue
            extract = audio[start_ms:end_ms]
            if len(extract) == 0 or extract.frame_count() == 0:
                continue
            seg_path = os.path.join(seg_dir, f"{tier}_{start_ms}_{end_ms}.wav")
            extract.export(seg_path, format="wav")
            segments.append({
                "audio": seg_path,
                "speaker": tier,
                "timecodes": f"[{start_ms}, {end_ms}]",
                "duration_s": round(duration_s, 3),
                "ref_text": (value or "").strip(),
            })

    return segments


# ---------------------------------------------------------------------------
# Single benchmark run
# ---------------------------------------------------------------------------

def run_benchmark(
    segments: list[dict],
    model_id: str,
    device: str,
    faster: bool,
    language: str,
) -> dict:
    """
    Charger le backend et transcrire tous les segments.

    Retourne un dict avec :
      texts, load_time_s, inference_total_s, seg_times, rtf
    """
    total_audio_s = sum(s["duration_s"] for s in segments)

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    backend = load_asr_model(model_id, device, faster=faster)
    load_time = time.perf_counter() - t0

    texts = []
    seg_times = []

    t_inf_start = time.perf_counter()
    for seg in segments:
        t_seg = time.perf_counter()
        text = backend.transcribe(seg["audio"], language)
        seg_times.append(round(time.perf_counter() - t_seg, 4))
        texts.append(text)
    total_inference = time.perf_counter() - t_inf_start

    del backend
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    rtf = total_inference / total_audio_s if total_audio_s > 0 else float("nan")

    return {
        "texts": texts,
        "load_time_s": round(load_time, 3),
        "inference_total_s": round(total_inference, 3),
        "mean_seg_s": round(total_inference / len(segments), 4) if segments else 0,
        "rtf": round(rtf, 4),
        "seg_times": seg_times,
    }


# ---------------------------------------------------------------------------
# WER / CER (optionnel)
# ---------------------------------------------------------------------------

def compute_wer(df: pd.DataFrame, run_cols: list[str], output_dir: str) -> None:
    try:
        from jiwer import wer, cer
    except ImportError:
        print("\n[!] jiwer non installé — WER ignoré. (pip install jiwer)")
        return

    mask = df["ref_text"].str.strip().ne("")
    if not mask.any():
        return

    ref = df.loc[mask, "ref_text"].tolist()
    print("\n" + "=" * 60)
    print(f"WER / CER  (n={len(ref)} segments avec référence)")
    print("=" * 60)

    wer_rows = []
    for col in run_cols:
        if col not in df.columns:
            continue
        hyp = df.loc[mask, col].fillna("").tolist()
        w = wer(ref, hyp)
        c = cer(ref, hyp)
        print(f"  {col:<25s}  WER={w:.3f}  CER={c:.3f}")
        wer_rows.append({"run": col, "wer": round(w, 4), "cer": round(c, 4), "n_segments": len(ref)})

    pd.DataFrame(wer_rows).to_csv(
        os.path.join(output_dir, "wer_summary.tsv"), sep="\t", index=False
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark ASR : WhisperHF vs faster-whisper × CPU/CUDA.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--eaf", required=True,
                        help="Fichier EAF diarisé en entrée.")
    parser.add_argument("--wav", required=True,
                        help="Fichier audio correspondant.")
    parser.add_argument("--model-id", default="openai/whisper-large-v3-turbo",
                        help="Modèle pour le backend transformers (Hub HF ou chemin local).")
    parser.add_argument("--faster-model-id", default=None,
                        help=(
                            "Modèle pour le backend faster-whisper. "
                            "Doit être au format CTranslate2 : nom de taille "
                            "('large-v3-turbo'), ID HuggingFace CTranslate2 "
                            "('Systran/faster-whisper-large-v3-turbo'), "
                            "ou chemin local vers un dossier CTranslate2. "
                            "Si non spécifié, utilise --model-id (risque d'erreur "
                            "si le modèle n'est pas au format CTranslate2)."
                        ))
    parser.add_argument("--language", default="fr",
                        help="Code langue ISO (ex : fr, en, ht).")
    parser.add_argument("--output-dir", default="./benchmark_results",
                        help="Dossier de sortie.")
    parser.add_argument("--skip-cpu", action="store_true",
                        help="Ne pas tester sur CPU (peut être très long).")
    parser.add_argument("--skip-hf", action="store_true",
                        help="Ne pas tester le backend transformers (WhisperHF).")
    parser.add_argument("--skip-faster", action="store_true",
                        help="Ne pas tester le backend faster-whisper.")
    args = parser.parse_args()

    cuda_available = torch.cuda.is_available()
    os.makedirs(args.output_dir, exist_ok=True)

    faster_model_id = args.faster_model_id or args.model_id

    # ------------------------------------------------------------------
    # 1. Extraction des segments
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"Extraction des segments depuis : {args.eaf}")
    print("=" * 60)
    seg_dir = os.path.join(args.output_dir, "segments")
    segments = extract_segments(args.eaf, args.wav, seg_dir)
    total_audio_s = sum(s["duration_s"] for s in segments)
    print(f"  {len(segments)} segments extraits  |  durée totale : {total_audio_s:.1f} s")

    if not segments:
        print("Aucun segment valide trouvé. Vérifiez le EAF et le WAV.")
        return

    # ------------------------------------------------------------------
    # 2. Définir les runs à effectuer
    # ------------------------------------------------------------------
    runs: list[tuple[str, str]] = []   # (backend_name, device)

    for bname, skip_flag in [("hf", args.skip_hf), ("faster", args.skip_faster)]:
        if skip_flag:
            continue
        if not args.skip_cpu:
            runs.append((bname, "cpu"))
        if cuda_available:
            runs.append((bname, "cuda"))
        else:
            print(f"  [!] CUDA non disponible — run {bname}/cuda ignoré.")

    if not runs:
        print("Aucun run configuré. Vérifiez --skip-* .")
        return

    # ------------------------------------------------------------------
    # 3. Exécution des runs
    # ------------------------------------------------------------------
    all_results: dict[str, dict] = {}
    timing_rows = []

    for bname, device in runs:
        label = f"{bname}_{device}"
        print(f"\n{'=' * 60}")
        model_id_for_run = faster_model_id if bname == "faster" else args.model_id
        print(f"Run : {label}  [{model_id_for_run}]")
        print("=" * 60)

        try:
            res = run_benchmark(segments, model_id_for_run, device,
                                faster=(bname == "faster"), language=args.language)
            all_results[label] = res

            print(f"  Chargement modèle  : {res['load_time_s']:.3f} s")
            print(f"  Inférence totale   : {res['inference_total_s']:.3f} s")
            print(f"  Temps moy/segment  : {res['mean_seg_s']:.4f} s")
            print(f"  RTF                : {res['rtf']:.4f}x  "
                  f"({'plus rapide' if res['rtf'] < 1 else 'plus lent'} que le temps réel)")

            timing_rows.append({
                "backend": bname,
                "device": device,
                "model_load_s": res["load_time_s"],
                "inference_total_s": res["inference_total_s"],
                "mean_seg_s": res["mean_seg_s"],
                "rtf": res["rtf"],
                "n_segments": len(segments),
                "total_audio_s": round(total_audio_s, 1),
            })

        except Exception as exc:
            print(f"  ERREUR : {exc}")

    if not all_results:
        print("\nAucun run n'a abouti.")
        return

    # ------------------------------------------------------------------
    # 4. Tableau de comparaison des transcriptions
    # ------------------------------------------------------------------
    df = pd.DataFrame({
        "speaker":    [s["speaker"]    for s in segments],
        "timecodes":  [s["timecodes"]  for s in segments],
        "duration_s": [s["duration_s"] for s in segments],
        "ref_text":   [s["ref_text"]   for s in segments],
    })
    run_cols = []
    for label, res in all_results.items():
        df[label] = res["texts"]
        run_cols.append(label)

    seg_path = os.path.join(args.output_dir, "segments_comparison.tsv")
    df.to_csv(seg_path, sep="\t", index=False)

    # ------------------------------------------------------------------
    # 5. Tableau des temps
    # ------------------------------------------------------------------
    timing_df = pd.DataFrame(timing_rows)
    timing_path = os.path.join(args.output_dir, "timing_summary.tsv")
    timing_df.to_csv(timing_path, sep="\t", index=False)

    print(f"\n{'=' * 60}")
    print("RÉSUMÉ DES TEMPS DE TRAITEMENT")
    print("=" * 60)
    print(timing_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 6. WER / CER si texte de référence disponible
    # ------------------------------------------------------------------
    if df["ref_text"].str.strip().ne("").any():
        compute_wer(df, run_cols, args.output_dir)
    else:
        print("\n[i] Aucun texte de référence dans le EAF — WER non calculé.")

    # ------------------------------------------------------------------
    # 7. Récap
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"Résultats sauvegardés dans : {args.output_dir}/")
    print(f"  segments_comparison.tsv")
    print(f"  timing_summary.tsv")
    if os.path.exists(os.path.join(args.output_dir, "wer_summary.tsv")):
        print(f"  wer_summary.tsv")
    print("=" * 60)


if __name__ == "__main__":
    main()
