"""Recompensas de GRPO de Music Flamingo (paper §3.3).

* Format reward:   1 si la salida es exactamente ``<think>...</think><answer>...</answer>``, si no 0.
* Accuracy reward: (QA) coincidencia normalizada entre la respuesta extraída y la verdad.
* Structured thinking reward: (captions) fracción de categorías de metadatos estructurados
  (Genre, BPM, Key, Meter, Instruments, ...) cuyo valor aparece en el caption generado.

Recompensa total = format + (accuracy | structured), según el tipo de muestra.
"""

from __future__ import annotations

import re
import string

FORMAT_RE = re.compile(r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def format_reward(completion: str) -> float:
    return 1.0 if FORMAT_RE.match(completion) else 0.0


def extract_answer(completion: str) -> str:
    m = ANSWER_RE.search(completion)
    return (m.group(1) if m else completion).strip()


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"^\(?[a-j]\)\s*", "", text)  # quita "(A) " de opciones múltiples
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def accuracy_reward(completion: str, ground_truth: str) -> float:
    pred, gt = normalize(extract_answer(completion)), normalize(ground_truth)
    if not gt:
        return 0.0
    if pred == gt:
        return 1.0
    # opción múltiple: "(B) Rock" vs "B" / "Rock"
    letter = re.match(r"^\(?([a-j])\)", ground_truth.strip().lower())
    if letter and extract_answer(completion).strip().lower().strip("() .") == letter.group(1):
        return 1.0
    return 0.0


def _values(v) -> list[str]:
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    return [s for s in re.split(r"[;,]", str(v)) if s.strip()]


def structured_thinking_reward(completion: str, metadata: dict) -> float:
    """Para cada categoría, cuenta acierto si alguno de sus valores aparece en el caption.

    BPM se acepta con tolerancia ±4%. Se normaliza por el número de categorías.
    """
    if not metadata:
        return 0.0
    text = normalize(completion)
    hits = 0.0
    for key, val in metadata.items():
        if key.lower() == "bpm":
            try:
                target = float(re.findall(r"[\d.]+", str(val))[0])
            except (IndexError, ValueError):
                continue
            nums = [float(x) for x in re.findall(r"\b(\d{2,3}(?:\.\d+)?)\s*(?:bpm|beats)", completion.lower())]
            hits += float(any(abs(n - target) <= 0.04 * target for n in nums))
            continue
        vals = [normalize(x) for x in _values(val)]
        vals = [x for x in vals if x]
        if vals:
            hits += sum(x in text for x in vals) / len(vals)
    return hits / len(metadata)


def total_reward(completion: str, sample: dict, think: bool = True) -> float:
    """``sample`` contiene ``answer`` (QA) y/o ``metadata`` (caption)."""
    r = format_reward(completion) if think else 0.0
    if sample.get("answer") is not None:
        r += accuracy_reward(completion, sample["answer"])
    elif sample.get("metadata"):
        r += structured_thinking_reward(extract_answer(completion), sample["metadata"])
    return r
