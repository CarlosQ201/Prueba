"""Formato de datos (JSONL) y conversión a conversaciones.

Cada línea es un ejemplo. Tipos admitidos (estilo MF-Skills / MF-Think):

  QA:       {"audio": "a.mp3", "question": "What key is this song in?", "answer": "D major"}
  Caption:  {"audio": "a.mp3", "question": "Describe this track...", "caption": "...", "metadata": {...}}
  CoT:      {"audio": "a.mp3", "question": "...", "think": "razonamiento...", "answer": "..."}
  Libre:    {"audio": "a.mp3", "conversations": [{"role": "user", "content": "..."}, {"role": "assistant", ...}]}

``audio`` puede ser una ruta o se puede pasar el array directamente en memoria.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from torch.utils.data import Dataset


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_conversation(ex: dict, with_target: bool = True, think_format: bool = False) -> list[dict]:
    if "conversations" in ex:
        conv = [dict(m) for m in ex["conversations"]]
        if ex.get("audio") is not None:
            first = conv[0]
            first["content"] = [{"type": "audio", "audio": ex["audio"]}, {"type": "text", "text": first["content"]}]
        return conv if with_target else [m for m in conv if m["role"] != "assistant"]

    user = [{"type": "text", "text": ex.get("question", "Describe this track in full detail.")}]
    if ex.get("audio") is not None:
        user.insert(0, {"type": "audio", "audio": ex["audio"]})
    conv = [{"role": "user", "content": user}]
    if with_target:
        final = ex.get("answer") if ex.get("answer") is not None else ex.get("caption", "")
        if think_format or ex.get("think"):
            target = f"<think>{ex.get('think', '')}</think><answer>{final}</answer>"
        else:
            target = final
        conv.append({"role": "assistant", "content": target})
    return conv


class ConversationDataset(Dataset):
    def __init__(self, examples: list[dict], think: bool = False):
        self.examples, self.think = examples, think

    @classmethod
    def from_jsonl(cls, path, think: bool = False):
        return cls(read_jsonl(path), think)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return to_conversation(self.examples[i], with_target=True, think_format=self.think)


class Collator:
    def __init__(self, processor, think: bool = False):
        self.processor, self.think = processor, think

    def __call__(self, convs: list[list[dict]]) -> dict:
        return self.processor(convs, add_generation_prompt=False, output_labels=True, think=self.think)


def train_val_split(examples: list[dict], val_frac: float = 0.02, seed: int = 0):
    ex = list(examples)
    random.Random(seed).shuffle(ex)
    n = max(1, int(len(ex) * val_frac)) if len(ex) > 1 else 0
    return ex[n:], ex[:n]
