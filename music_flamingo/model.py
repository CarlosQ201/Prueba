"""MusicFlamingo: AF-Whisper + RoTE + proyector MLP + LLM Qwen2.5.

    audio ─► log-mel (ventanas de 30 s) ─► AF-Whisper ─► RoTE ─► MLP ─┐
                                                                    ├─► Qwen2.5 ─► texto
    texto ─► tokenizer ─► embeddings (con marcadores <sound>) ──────┘

Los embeddings de audio sustituyen, en orden, a los tokens ``<sound>`` del prompt.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .config import MusicFlamingoConfig
from .encoder import AFWhisperEncoder, AudioProjector, feat_extract_output_lengths
from .llm import Qwen2Model
from .rote import RotaryTimeEmbedding, apply_rotary_time_emb


@dataclass
class ModelOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    past_key_values: list | None = None


class MusicFlamingoForConditionalGeneration(nn.Module):
    def __init__(self, config: MusicFlamingoConfig):
        super().__init__()
        self.config = config
        self.audio_tower = AFWhisperEncoder(config.audio_config)
        self.pos_emb = RotaryTimeEmbedding(config.rote, config.audio_config.hidden_size) if config.rote.enabled else None
        self.multi_modal_projector = AudioProjector(
            config.audio_config.hidden_size, config.text_config.hidden_size, config.projector_bias
        )
        self.language_model = Qwen2Model(config.text_config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        if config.text_config.tie_word_embeddings:
            self.lm_head.weight = self.language_model.embed_tokens.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module, std: float = 0.02):
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=std)

    # ------------------------------------------------------------ utilidades
    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lm_head.weight.dtype

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def gradient_checkpointing_enable(self):
        self.audio_tower.gradient_checkpointing = True
        self.language_model.gradient_checkpointing = True

    def freeze(self, audio_tower: bool = False, projector: bool = False, language_model: bool = False):
        """Congela componentes (útil para reproducir las etapas de entrenamiento de AF3/MF)."""
        for mod, flag in ((self.audio_tower, audio_tower), (self.multi_modal_projector, projector)):
            mod.requires_grad_(not flag)
        self.language_model.requires_grad_(not language_model)
        self.lm_head.requires_grad_(not language_model)
        self.audio_tower.embed_positions.requires_grad_(False)

    # ------------------------------------------------------------ audio
    def _window_indices(self, input_ids: torch.Tensor, post_lengths: torch.Tensor) -> torch.Tensor:
        """Índice de cada ventana dentro de su audio (0,1,2,... y reinicia en el siguiente audio).

        Se deduce de las rachas contiguas de tokens <sound> en ``input_ids``, igual que el checkpoint.
        """
        mask = (input_ids == self.config.audio_token_id).int()
        diff = torch.diff(F.pad(mask, (1, 1)), dim=1)
        starts = torch.where(diff == 1)[1]
        ends = torch.where(diff == -1)[1]
        run_lengths = (ends - starts).tolist()
        idx, run, filled, w = [], 0, 0, 0
        for n in post_lengths.tolist():
            if run < len(run_lengths) and filled >= run_lengths[run]:
                run, filled, w = run + 1, 0, 0
            idx.append(w)
            w, filled = w + 1, filled + n
        if sum(run_lengths) != int(post_lengths.sum()):
            raise ValueError(
                f"Nº de tokens <sound> ({sum(run_lengths)}) != nº de embeddings de audio ({int(post_lengths.sum())})"
            )
        return torch.tensor(idx, device=post_lengths.device)

    def get_audio_features(
        self, input_features: torch.Tensor, input_features_mask: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Devuelve los embeddings de audio ya proyectados, concatenados (N_tokens_audio, d_text)."""
        hidden = self.audio_tower(input_features, input_features_mask)
        _, post_lengths = feat_extract_output_lengths(input_features_mask.sum(-1).long())
        if self.pos_emb is not None:
            if input_ids is not None:
                win = self._window_indices(input_ids, post_lengths)
            else:
                win = torch.zeros(hidden.shape[0], device=hidden.device)
            ts = self.pos_emb.window_timestamps(win.to(hidden.device), hidden.shape[1])
            cos, sin = self.pos_emb(ts, hidden.shape[1])
            hidden = apply_rotary_time_emb(hidden, cos, sin)
        embeds = self.multi_modal_projector(hidden)
        valid = torch.arange(embeds.shape[1], device=embeds.device)[None, :] < post_lengths.to(embeds.device)[:, None]
        return embeds[valid]

    def build_inputs_embeds(self, input_ids, input_features=None, input_features_mask=None) -> torch.Tensor:
        embeds = self.language_model.embed_tokens(input_ids)
        if input_features is not None:
            audio = self.get_audio_features(input_features.to(self.dtype), input_features_mask, input_ids)
            mask = (input_ids == self.config.audio_token_id).unsqueeze(-1).expand_as(embeds)
            if mask.sum() != audio.numel():
                raise ValueError("Los tokens <sound> no coinciden con los embeddings de audio")
            embeds = embeds.masked_scatter(mask, audio.to(embeds.dtype))
        return embeds

    # ------------------------------------------------------------ forward
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        past_key_values: list | None = None,
        use_cache: bool = False,
        position_ids: torch.Tensor | None = None,
        **_,
    ) -> ModelOutput:
        if inputs_embeds is None:
            inputs_embeds = self.build_inputs_embeds(input_ids, input_features, input_features_mask)
        hidden, cache = self.language_model(inputs_embeds, attention_mask, position_ids, past_key_values, use_cache)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1), ignore_index=-100
            )
        return ModelOutput(logits=logits, loss=loss, past_key_values=cache)

    # ------------------------------------------------------------ generación
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | list[int] | None = None,
        num_return_sequences: int = 1,
        **_,
    ) -> torch.Tensor:
        """Generación autoregresiva con KV-cache. Devuelve prompt + tokens nuevos (B·n, T+new)."""
        eos = eos_token_id if eos_token_id is not None else self.config.eos_token_id
        eos = torch.tensor([eos] if isinstance(eos, int) else list(eos), device=input_ids.device)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        embeds = self.build_inputs_embeds(input_ids, input_features, input_features_mask)
        if num_return_sequences > 1:
            input_ids = input_ids.repeat_interleave(num_return_sequences, 0)
            attention_mask = attention_mask.repeat_interleave(num_return_sequences, 0)
            embeds = embeds.repeat_interleave(num_return_sequences, 0)

        out = self(inputs_embeds=embeds, attention_mask=attention_mask, use_cache=True)
        cache, logits = out.past_key_values, out.logits[:, -1]
        seqs, finished = input_ids, torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        pad = self.config.pad_token_id
        for _ in range(max_new_tokens):
            logits = logits.float()
            if repetition_penalty != 1.0:
                prev = torch.gather(logits, 1, seqs)
                prev = torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty)
                logits = logits.scatter(1, seqs, prev)
            next_tok = _sample(logits, do_sample, temperature, top_p, top_k)
            next_tok = torch.where(finished, torch.full_like(next_tok, pad), next_tok)
            seqs = torch.cat([seqs, next_tok[:, None]], dim=1)
            finished |= torch.isin(next_tok, eos)
            if finished.all():
                break
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_tok)[:, None]], dim=1)
            emb = self.language_model.embed_tokens(next_tok[:, None])
            out = self(inputs_embeds=emb, attention_mask=attention_mask, past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, out.logits[:, -1]
        return seqs


def _sample(logits: torch.Tensor, do_sample: bool, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
    if not do_sample or temperature <= 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum = sorted_logits.softmax(-1).cumsum(-1)
        remove = cum - sorted_logits.softmax(-1) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
    return torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
