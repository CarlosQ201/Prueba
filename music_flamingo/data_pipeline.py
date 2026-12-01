"""Pipeline de anotación estilo MF-Skills / MF-Think (paper §3.2-3.3, Fig. 2).

  1. Caption inicial corto por segmento de 30 s (cualquier modelo de audio existente).
  2. Metadatos MIR "fiables": tempo/beats, tonalidad, acordes, letra.
     (El paper usa madmom, essentia, Chordino y Parakeet; aquí un extractor ligero con librosa,
      con huecos para conectar esas herramientas si están instaladas.)
  3. Un LLM genera el caption multi-aspecto (~450 palabras) y QA por habilidades.
  4. Filtro de calidad con un LLM/MLLM juez.
  5. (MF-Think) cadenas de razonamiento <think> ancladas en teoría musical.

Este módulo implementa los pasos 2 y los *prompts* de 3-5; el LLM se inyecta como función
``llm(prompt: str) -> str`` para poder usar cualquier proveedor (local u API).
"""

from __future__ import annotations

import json
from typing import Callable

import numpy as np

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Perfiles de Krumhansl-Kessler
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
CHORD_TEMPLATES = {
    **{f"{k}": np.roll([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], i) for i, k in enumerate(KEYS)},
    **{f"{k}m": np.roll([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], i) for i, k in enumerate(KEYS)},
}


def estimate_key(chroma_mean: np.ndarray) -> str:
    best, name = -np.inf, ""
    for i, k in enumerate(KEYS):
        for prof, mode in ((MAJOR_PROFILE, "major"), (MINOR_PROFILE, "minor")):
            c = np.corrcoef(np.roll(prof, i), chroma_mean)[0, 1]
            if c > best:
                best, name = c, f"{k} {mode}"
    return name


def estimate_chords(chroma: np.ndarray, beat_frames: np.ndarray) -> list[str]:
    """Acorde (triada mayor/menor) por beat mediante plantillas; colapsa repeticiones."""
    names = list(CHORD_TEMPLATES)
    T = np.stack([CHORD_TEMPLATES[n] / np.linalg.norm(CHORD_TEMPLATES[n]) for n in names])
    bounds = np.concatenate([[0], beat_frames, [chroma.shape[1]]]).astype(int)
    seq = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        v = chroma[:, a:b].mean(1)
        seq.append(names[int(np.argmax(T @ (v / (np.linalg.norm(v) + 1e-8))))])
    out = [c for i, c in enumerate(seq) if i == 0 or c != seq[i - 1]]
    return out


def extract_mir_metadata(wav: np.ndarray, sr: int = 16000, transcriber: Callable | None = None) -> dict:
    """Tempo, tonalidad, progresión de acordes, duración y (opcional) letra."""
    import librosa  # dependencia opcional

    tempo, beats = librosa.beat.beat_track(y=wav, sr=sr)
    chroma = librosa.feature.chroma_cqt(y=wav, sr=sr)
    meta = {
        "duration_s": round(len(wav) / sr, 2),
        "bpm": round(float(np.atleast_1d(tempo)[0]), 1),
        "key": estimate_key(chroma.mean(1)),
        "chords": estimate_chords(chroma, beats)[:64],
    }
    if transcriber is not None:  # p. ej. Parakeet / Whisper para la letra
        meta["lyrics"] = transcriber(wav, sr)
    return meta


# ------------------------------------------------------------------ prompts
CAPTION_PROMPT = """You are an expert musicologist. Using the short segment captions and the reliable MIR
metadata below, write ONE detailed, layered caption (~450 words) of the full song covering:
(a) low-level info: tempo/BPM, key, meter; (b) instrumentation & production; (c) lyrics and lyrical
themes, with structural segmentation (verse/chorus/bridge); (d) song structure & dynamics;
(e) theoretical insight (chord transitions, harmonic movement); (f) overall mood & cultural context.
Trust the metadata for tempo/key/chords. Do not invent lyrics that are not given.

Segment captions:
{segment_captions}

MIR metadata (JSON):
{metadata}
"""

QA_PROMPT = """Using the caption and metadata of a song, write {n} challenging question-answer pairs that require
actually listening to the audio. Cover these skills: temporal understanding, attribute identification,
harmonic & theoretical analysis, lyric and vocal grounding, comparative and structural reasoning.
Use multiple choice with 4-10 plausible distractors for half of them. Return JSON list of
{{"skill":..., "question":..., "answer":...}}.

Caption:
{caption}

Metadata:
{metadata}
"""

STRUCTURED_META_PROMPT = """Extract structured metadata from this music caption as a JSON object with keys:
Genre, BPM, Key, Meter, Structure, Instruments, Vocal Character, Lyric Themes, Theory, Mix Notes, Dynamics.
Use short comma-separated values.

Caption:
{caption}
"""

COT_PROMPT = """You are a music theory expert. Given a question about a song, its answer, and metadata, write a
step-by-step reasoning chain (150-400 words) grounded in music theory and in what is audible
(tempo, harmony, timbre, structure, lyrics) that leads to the answer. Do not mention the metadata
explicitly; reason as if listening.

Question: {question}
Answer: {answer}
Metadata: {metadata}
"""

VERIFY_PROMPT = """Rate whether the following caption/QA is accurate, specific and consistent with the metadata.
Reply with only YES or NO.

Metadata: {metadata}
Text: {text}
"""


def build_mf_skills_example(
    audio_path: str, wav: np.ndarray, segment_captions: list[str], llm: Callable[[str], str], n_qa: int = 5
) -> list[dict]:
    """Genera ejemplos (caption + QA) para una canción. Devuelve líneas JSONL listas para entrenar."""
    meta = extract_mir_metadata(wav)
    meta_s = json.dumps(meta, ensure_ascii=False)
    caption = llm(CAPTION_PROMPT.format(segment_captions="\n".join(segment_captions), metadata=meta_s))
    if llm(VERIFY_PROMPT.format(metadata=meta_s, text=caption)).strip().upper().startswith("NO"):
        return []
    structured = _safe_json(llm(STRUCTURED_META_PROMPT.format(caption=caption)), {})
    out = [{"audio": audio_path, "question": "Describe this track in full detail.", "caption": caption,
            "metadata": structured}]
    for qa in _safe_json(llm(QA_PROMPT.format(n=n_qa, caption=caption, metadata=meta_s)), []):
        if isinstance(qa, dict) and "question" in qa and "answer" in qa:
            out.append({"audio": audio_path, "question": qa["question"], "answer": str(qa["answer"]),
                        "skill": qa.get("skill")})
    return out


def add_chain_of_thought(example: dict, metadata: dict, llm: Callable[[str], str]) -> dict:
    """Convierte un ejemplo QA en uno de MF-Think añadiendo ``think``."""
    final = example.get("answer") or example.get("caption", "")
    think = llm(COT_PROMPT.format(question=example["question"], answer=final, metadata=json.dumps(metadata)))
    return {**example, "think": think.strip()}


def _safe_json(text: str, default):
    try:
        s = text[text.find("[") if text.strip().startswith("[") or "{" not in text else text.find("{"):]
        return json.loads(s)
    except Exception:
        try:
            return json.loads(text)
        except Exception:
            return default
