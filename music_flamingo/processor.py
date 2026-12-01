"""Tokenizer + plantilla de chat + audio -> tensores listos para el modelo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .audio import extract_features, load_audio, split_into_windows
from .config import MusicFlamingoConfig
from .encoder import feat_extract_output_lengths

SYSTEM_PROMPT_2601 = (
    "You are Music Flamingo, a multimodal assistant for language and music. On each turn you receive an audio clip "
    "which contains music and optional text, you will receive at least one or both; use your world knowledge and "
    "reasoning to help the user with any task. Interpret the entirety of the content any input music--regardlenss of "
    "whether the user calls it audio, music, or sound."
)
SYSTEM_PROMPT_V1 = "You are a helpful assistant."
THINK_SUFFIX = " Output the thinking process in <think></think> and final answer in <answer></answer>."

AUDIO_TOKEN, AUDIO_BOS, AUDIO_EOS = "<sound>", "<|sound_bos|>", "<|sound_eos|>"


# ---------------------------------------------------------------- tokenizers
class HFTokenizer:
    """Envoltorio de ``tokenizers`` sobre el ``tokenizer.json`` oficial (Qwen2.5 + tokens de audio)."""

    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer

        p = Path(path)
        self.tok = Tokenizer.from_file(str(p / "tokenizer.json" if p.is_dir() else p))

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def token_to_id(self, t: str) -> int | None:
        return self.tok.token_to_id(t)


class ByteTokenizer:
    """Tokenizer de bytes mínimo para el preset ``tiny`` (sin descargas). Ids 0..255 = bytes."""

    SPECIALS = ["<|im_start|>", "<|im_end|>", "[PAD]", AUDIO_TOKEN, AUDIO_BOS, AUDIO_EOS]

    def __init__(self, cfg: MusicFlamingoConfig):
        v = cfg.text_config.vocab_size
        self.special = {
            "<|im_start|>": v - 6,
            "<|im_end|>": cfg.eos_token_id,
            "[PAD]": cfg.pad_token_id,
            AUDIO_TOKEN: cfg.audio_token_id,
            AUDIO_BOS: cfg.audio_bos_token_id,
            AUDIO_EOS: cfg.audio_eos_token_id,
        }
        self.inv = {i: s for s, i in self.special.items() if i is not None}

    def encode(self, text: str) -> list[int]:
        ids, i = [], 0
        while i < len(text):
            for s, sid in self.special.items():
                if sid is not None and text.startswith(s, i):
                    ids.append(sid)
                    i += len(s)
                    break
            else:
                ids.extend(text[i].encode("utf-8"))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        out, buf = [], bytearray()
        for i in ids:
            i = int(i)
            if i < 256:
                buf.append(i)
                continue
            out.append(buf.decode("utf-8", "replace"))
            buf = bytearray()
            if not skip_special_tokens and i in self.inv:
                out.append(self.inv[i])
        out.append(buf.decode("utf-8", "replace"))
        return "".join(out)

    def token_to_id(self, t: str) -> int | None:
        return self.special.get(t)


# ---------------------------------------------------------------- processor
@dataclass
class Message:
    role: str
    content: str | list[dict]


class MusicFlamingoProcessor:
    def __init__(self, tokenizer, config: MusicFlamingoConfig, system_prompt: str | None = None):
        self.tokenizer = tokenizer
        self.config = config
        if system_prompt is None:
            system_prompt = SYSTEM_PROMPT_2601 if config.rote.enabled else SYSTEM_PROMPT_V1
        self.system_prompt = system_prompt

    # ---- plantilla de chat (idéntica a chat_template.jinja del checkpoint)
    def render_chat(self, messages: list[dict], add_generation_prompt: bool = True) -> tuple[str, list]:
        """Devuelve el texto con marcadores <sound> y la lista de audios en orden."""
        text, audios = "", []
        if messages[0]["role"] != "system":
            text += f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
        for m in messages:
            if m.get("content") is None:
                continue
            text += f"<|im_start|>{m['role']}\n"
            if isinstance(m["content"], str):
                text += m["content"]
            else:
                found, buf = False, ""
                for c in m["content"]:
                    if c.get("type") == "audio" or "audio" in c:
                        found = True
                        audios.append(c.get("audio", c.get("path")))
                    elif c.get("type") == "text" or "text" in c:
                        buf += c["text"]
                text += (AUDIO_TOKEN if found else "") + buf
            text += "<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text, audios

    # ---- audio
    def _audio_to_windows(self, audio) -> list[np.ndarray]:
        cfg = self.config
        if isinstance(audio, (str, Path)):
            audio = load_audio(str(audio), cfg.sampling_rate)
        audio = np.asarray(audio, dtype=np.float32)
        return split_into_windows(audio, cfg.sampling_rate, cfg.chunk_length_s, cfg.max_audio_len_s)

    def _audio_placeholder(self, n_tokens: int) -> list[int]:
        cfg = self.config
        ids = [cfg.audio_token_id] * n_tokens
        if cfg.audio_bos_token_id is not None:
            ids = [cfg.audio_bos_token_id] + ids + [cfg.audio_eos_token_id]
        return ids

    def _tokenize_with_audio(self, text: str, n_tokens_per_audio: list[int]) -> list[int]:
        parts = text.split(AUDIO_TOKEN)
        if len(parts) - 1 != len(n_tokens_per_audio):
            raise ValueError("Número de marcadores <sound> distinto del número de audios")
        ids: list[int] = []
        for i, part in enumerate(parts):
            ids += self.tokenizer.encode(part)
            if i < len(n_tokens_per_audio):
                ids += self._audio_placeholder(n_tokens_per_audio[i])
        return ids

    def __call__(
        self,
        conversations: list[dict] | list[list[dict]],
        add_generation_prompt: bool = True,
        output_labels: bool = False,
        think: bool = False,
    ) -> dict:
        """Procesa una conversación o un batch. Con ``output_labels`` solo se entrena sobre las respuestas
        del asistente. Con ``think`` se añade la instrucción de razonamiento de MF-Think."""
        if conversations and isinstance(conversations[0], dict):
            conversations = [conversations]
        all_ids, all_labels, feats, masks = [], [], [], []
        for conv in conversations:
            if think:
                conv = _add_think_suffix(conv)
            text, audios = self.render_chat(conv, add_generation_prompt)
            n_tokens = []
            for a in audios:
                f, m = extract_features(self._audio_to_windows(a), self.config.audio_config.num_mel_bins,
                                        self.config.sampling_rate, self.config.chunk_length_s)
                feats.append(f)
                masks.append(m)
                n_tokens.append(int(feat_extract_output_lengths(m.sum(-1))[1].sum()))
            ids = self._tokenize_with_audio(text, n_tokens)
            all_ids.append(ids)
            if output_labels:
                all_labels.append(self._assistant_labels(ids))

        # padding a la izquierda (estándar para generación por lotes)
        max_len = max(len(x) for x in all_ids)
        pad = self.config.pad_token_id
        input_ids = torch.full((len(all_ids), max_len), pad, dtype=torch.long)
        attn = torch.zeros_like(input_ids)
        labels = torch.full_like(input_ids, -100)
        for i, ids in enumerate(all_ids):
            input_ids[i, max_len - len(ids):] = torch.tensor(ids)
            attn[i, max_len - len(ids):] = 1
            if output_labels:
                labels[i, max_len - len(ids):] = torch.tensor(all_labels[i])
        out = {"input_ids": input_ids, "attention_mask": attn}
        if feats:
            out["input_features"] = torch.cat(feats)
            out["input_features_mask"] = torch.cat(masks)
        if output_labels:
            out["labels"] = labels
        return out

    def _assistant_labels(self, ids: list[int]) -> list[int]:
        """Etiquetas = tokens del asistente (incl. <|im_end|>), resto -100."""
        start = self.tokenizer.encode("<|im_start|>assistant\n")
        end_id = self.config.eos_token_id
        labels, i, inside = [-100] * len(ids), 0, False
        while i < len(ids):
            if not inside and ids[i : i + len(start)] == start:
                i += len(start)
                inside = True
                continue
            if inside:
                labels[i] = ids[i]
                if ids[i] == end_id:
                    inside = False
            i += 1
        return labels

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def batch_decode(self, seqs, skip_special_tokens: bool = True) -> list[str]:
        return [self.decode(s, skip_special_tokens) for s in seqs]


def _add_think_suffix(conv: list[dict]) -> list[dict]:
    conv = [dict(m) for m in conv]
    for m in reversed(conv):
        if m["role"] == "user":
            if isinstance(m["content"], str):
                m["content"] = m["content"] + THINK_SUFFIX
            else:
                m["content"] = list(m["content"]) + [{"type": "text", "text": THINK_SUFFIX}]
            break
    return conv
