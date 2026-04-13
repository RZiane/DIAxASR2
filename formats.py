"""EAF ↔ TextGrid conversion and EAF update from transcribed TSV."""

from __future__ import annotations

import os

import pandas as pd
import pympi


# ---------------------------------------------------------------------------
# Format conversions
# ---------------------------------------------------------------------------

def eaf_to_textgrid(eaf_path: str, textgrid_path: str) -> None:
    eaf = pympi.Elan.Eaf(eaf_path)
    tg = eaf.to_textgrid()
    tg.to_file(textgrid_path)


def textgrid_to_eaf(textgrid_path: str, eaf_path: str) -> None:
    tg = pympi.Praat.TextGrid(textgrid_path)
    eaf = tg.to_eaf(skipempty=True)
    eaf.to_file(eaf_path)


def convert_textgrid_dir_to_eaf(textgrid_dir: str, eaf_dir: str) -> str:
    """Convert all .TextGrid files in *textgrid_dir* to .eaf files in *eaf_dir*."""
    os.makedirs(eaf_dir, exist_ok=True)
    for fname in sorted(os.listdir(textgrid_dir)):
        if fname.lower().endswith(".textgrid"):
            src = os.path.join(textgrid_dir, fname)
            dst = os.path.join(eaf_dir, fname.replace(".TextGrid", ".eaf").replace(".textgrid", ".eaf"))
            textgrid_to_eaf(src, dst)
            print(f"[formats] {src} -> {dst}")
    return eaf_dir


def convert_eaf_dir_to_textgrid(eaf_dir: str, textgrid_dir: str) -> str:
    """Convert all .eaf files in *eaf_dir* to .TextGrid files in *textgrid_dir*."""
    os.makedirs(textgrid_dir, exist_ok=True)
    for fname in sorted(os.listdir(eaf_dir)):
        if fname.endswith(".eaf"):
            src = os.path.join(eaf_dir, fname)
            dst = os.path.join(textgrid_dir, fname.replace(".eaf", ".TextGrid"))
            eaf_to_textgrid(src, dst)
            print(f"[formats] {src} -> {dst}")
    return textgrid_dir


# ---------------------------------------------------------------------------
# EAF update from transcribed TSV
# ---------------------------------------------------------------------------

def update_eaf_from_tsv_dir(eaf_dir: str, tsv_dir: str, output_dir: str) -> str:
    """
    Write transcription text back into the EAF annotations.

    Only empty annotations or annotations whose value is ``"!"`` are updated
    (same semantics as the original DIAxASR pipeline).

    Returns:
        *output_dir*
    """
    os.makedirs(output_dir, exist_ok=True)

    for tsv_name in sorted(os.listdir(tsv_dir)):
        if not tsv_name.endswith(".tsv"):
            continue
        base = tsv_name[:-4]
        tsv_path = os.path.join(tsv_dir, tsv_name)
        eaf_path = os.path.join(eaf_dir, f"{base}.eaf")

        if not os.path.exists(eaf_path):
            print(f"[formats] EAF manquant pour {base}, ignoré.")
            continue

        eaf = pympi.Elan.Eaf(eaf_path)
        df = pd.read_csv(tsv_path, sep="\t", dtype={"text": str})
        df["text"] = df["text"].fillna("")

        for _, row in df.iterrows():
            speaker = row["speaker"]
            text = row["text"]
            timecodes = eval(row["timecodes"])  # noqa: S307 – trusted internal data
            start_ms, end_ms = int(timecodes[0]), int(timecodes[1])

            if speaker not in eaf.tiers:
                continue
            for ann_start, ann_end, ann_value in eaf.get_annotation_data_for_tier(speaker):
                if ann_start != start_ms or ann_end != end_ms:
                    continue
                ann_value_str = "" if pd.isna(ann_value) else str(ann_value).strip()
                if ann_value_str in ("", "!"):
                    eaf.remove_annotation(speaker, ann_start, ann_end)
                    eaf.add_annotation(speaker, ann_start, ann_end, value=text)

        out_path = os.path.join(output_dir, f"{base}.eaf")
        eaf.to_file(out_path)
        print(f"[formats] EAF mis à jour : {out_path}")

    return output_dir
