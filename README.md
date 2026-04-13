# DIAxASR v2 – Pipeline de Diarisation et Transcription Multiformat (EAF / TSV / TextGrid)

DIAxASR v2 est une librairie Python pour la segmentation, la diarisation et la transcription automatique de corpus oraux, avec compatibilité complète entre les formats **ELAN (.eaf)**, **Praat (.TextGrid)** et **TSV**. Cette version restructure le pipeline original sous forme de package installable, avec deux backends ASR au choix : **Whisper via transformers** (défaut) ou **faster-whisper** (option `--faster`).

Développé dans le cadre du projet [CAENNAIS](https://crisco.unicaen.fr/caennais-corpus-audio-detudiants-natifs-et-non-natifs-en-interactions/).

---

## Fonctionnalités principales

* Diarisation automatique avec [pyannote.audio](https://github.com/pyannote/pyannote-audio), compatible avec des modèles de segmentation fine-tunés via [diarizers](https://github.com/huggingface/diarizers).
* Découpage des fichiers audio et export des segments en `.tsv` ou `.eaf`.
* Transcription automatique avec deux backends au choix :
  * **Whisper (transformers)** — compatible avec tout checkpoint HuggingFace `openai/whisper-*` ou fine-tuné.
  * **faster-whisper** (`--faster`) — inférence CTranslate2, significativement plus rapide, notamment sur CPU en `int8`.
* Conversion automatique et bidirectionnelle entre les formats ELAN (`.eaf`) et Praat (`.TextGrid`).
* Mise à jour intelligente des fichiers ELAN avec les transcriptions obtenues.
* Filtrage automatique des segments trop longs (>30 s) pour fiabiliser l'ASR.
* Gestion automatique des dossiers temporaires et des conversions intermédiaires.
* Support CPU et GPU, détection automatique du device.
* Utilisable en **ligne de commande** ou comme **librairie Python**.

---

## Structure du package

```
DIAxASR_v2/
├── __init__.py       # exports publics
├── audio.py          # conversion audio → WAV mono 16 kHz
├── diarization.py    # pipeline pyannote
├── asr.py            # backends ASR (WhisperHF + FasterWhisper)
├── dataset.py        # extraction segments EAF → TSV + transcription
├── formats.py        # EAF ↔ TextGrid, mise à jour EAF depuis TSV
├── pipeline.py       # orchestration haut niveau
├── cli.py            # entry point CLI
└── setup.py          # installation pip
```

---

## Installation

### 1. Création de l'environnement Python

```bash
conda create -n diaxasr python=3.11
conda activate diaxasr
```

### 2. Installation du package

```bash
pip install -e DIAxASR_v2/
```

Pour utiliser un modèle de segmentation fine-tuné compatible avec [diarizers](https://github.com/huggingface/diarizers) :

```bash
git clone https://github.com/huggingface/diarizers.git
pip install -e diarizers/
```

Le backend faster-whisper est inclus dans les dépendances. Le pipeline pyannote nécessite un HuggingFace token (`--hf-token`).

---

## Utilisation en ligne de commande

Après installation, la commande `diaxasr` est disponible directement.

Modes disponibles :

* `--mode diarize` : segmentation et diarisation uniquement, export en `tsv`, `eaf` ou `textgrid`
* `--mode transcribe` : transcription à partir d'un dossier `.eaf` ou `.TextGrid` (conversion automatique)
* `--mode pipeline` : exécution complète de l'audio brut jusqu'à l'export des transcriptions

### Exemple — pipeline complet avec Whisper (transformers)

```bash
diaxasr \
  --mode pipeline \
  --wav-dir ./audio \
  --input-dir ./eaf \
  --output-dir ./outputs \
  --segmentation-model-id "votre_modele_pyan" \
  --hf-token "hf_xxxxxxxx" \
  --asr-model-id "openai/whisper-large-v3-turbo" \
  --language fr \
  --out-format textgrid
```

### Exemple — avec faster-whisper (`--faster`)

```bash
diaxasr \
  --mode pipeline \
  --wav-dir ./audio \
  --output-dir ./outputs \
  --hf-token "hf_xxxxxxxx" \
  --asr-model-id "openai/whisper-large-v3-turbo" \
  --language fr \
  --faster
```

Le flag `--faster` charge le modèle via `faster-whisper` (CTranslate2, int8). Recommandé pour des inférences rapides sur CPU ou GPU.

### Référence complète des arguments

| Argument | Description | Défaut |
|---|---|---|
| `--mode` | `diarize`, `transcribe` ou `pipeline` | requis |
| `--wav-dir` | Dossier des fichiers audio source | requis |
| `--output-dir` | Dossier de sortie | requis |
| `--hf-token` | Token HuggingFace pour pyannote | — |
| `--segmentation-model-id` | Modèle de segmentation pyannote custom | — |
| `--asr-model-id` | Modèle Whisper (Hub ou chemin local) | `openai/whisper-large-v3-turbo` |
| `--faster` | Utiliser faster-whisper au lieu de transformers | `False` |
| `--language` | Code langue ISO pour l'ASR (`fr`, `en`, `ht`…) | — |
| `--input-dir` | Dossier `.eaf` ou `.TextGrid` en entrée | — |
| `--out-format` | `tsv`, `eaf` ou `textgrid` | `tsv` |
| `--device` | `cpu` ou `cuda` (auto-détecté si absent) | auto |
| `--keep-temp-audio` | Conserver les WAV temporaires | `False` |

---

## Utilisation comme librairie Python

```python
from DIAxASR_v2 import run_pipeline

run_pipeline(
    wav_dir="./audio",
    output_dir="./outputs",
    mode="pipeline",
    hf_token="hf_xxxxxxxx",
    asr_model_id="openai/whisper-large-v3-turbo",
    language="fr",
    device="cuda",
    output_format="eaf",
    faster=True,          # active faster-whisper
)
```

Les modules peuvent aussi être utilisés indépendamment :

```python
from DIAxASR_v2 import load_asr_model, build_dataset_from_eaf_dir, transcribe_tsv_dir

# Charger uniquement le backend ASR
backend = load_asr_model("openai/whisper-large-v3-turbo", device="cuda", faster=True)
text = backend.transcribe("segment.wav", language="fr")

# Construire un dataset de segments depuis des EAF
tsv_dir = build_dataset_from_eaf_dir("./eaf", "./wav", "./outputs")

# Transcrire le dataset
transcribe_tsv_dir(tsv_dir, backend, language="fr", output_dir="./outputs/tsv_transcribed")
```

---

## Entrées et sorties prises en charge

* **Entrée** : dossier audio (`wav`, `mp3`, `m4a`, `flac`, etc.), dossier d'annotations ELAN (`.eaf`) ou Praat (`.TextGrid`)
* **Sortie** : `tsv`, `eaf`, `textgrid` (choix libre selon votre workflow)
* Conversion automatique : vous pouvez fournir uniquement des `.eaf` ou `.TextGrid`, la conversion s'effectue dans le pipeline
* Dossiers produits :

  * `outputs/tsv/` : métadonnées de segmentation/diarisation
  * `outputs/eaf/` : EAF issus de la diarisation
  * `outputs/tsv_transcribed/` : transcriptions segmentées
  * `outputs/eaf_updated/` : EAF mis à jour avec les transcriptions
  * `outputs/textgrid_updated/` : TextGrid générés automatiquement

---

## Points importants

* Les segments de plus de 30 secondes sont ignorés pour la transcription automatique.
* La mise à jour des EAF ne modifie que les intervalles vides ou balisés `"!"`.
* Le package crée tous les sous-dossiers nécessaires automatiquement.
* Vous pouvez utiliser vos propres modèles fine-tunés Pyannote/Whisper.
* Le pipeline détecte automatiquement le device (CPU ou GPU).

---

## Références et auteurs

Développé par Rayan Ziane dans le cadre du projet [CAENNAIS](https://crisco.unicaen.fr/caennais-corpus-audio-detudiants-natifs-et-non-natifs-en-interactions/).

* ASR : [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) ou [Rziane/whisper-large-v3-turbo-CAENNAIS_GB](https://huggingface.co/Rziane/whisper-large-v3-turbo-CAENNAIS_GB)
* Diarisation : [pyannote-audio](https://github.com/pyannote/pyannote-audio)
* faster-whisper : [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)
* ELAN : [MPI ELAN](https://archive.mpi.nl/tla/elan)
* Praat : [Praat](https://www.fon.hum.uva.nl/praat/)
