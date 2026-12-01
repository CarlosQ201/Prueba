"""Entrenamiento de Music Flamingo, siguiendo la receta del paper:

  1. (AF3 mejorado) alineación audio-texto: entrenar el proyector (encoder y LLM congelados).
  2. SFT completo sobre MF-Skills (captions largos + QA musicales).            -> ``train_sft(stage="full")``
  3. Cold-start de razonamiento con MF-Think (<think>/<answer>).               -> ``train_sft(think=True)``
  4. GRPO con recompensas de formato + precisión / structured-thinking.       -> ``train_grpo``
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from .data import Collator, ConversationDataset, to_conversation
from .model import MusicFlamingoForConditionalGeneration
from .rewards import total_reward


def _to(batch: dict, device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _autocast(device):
    dev = torch.device(device).type
    if dev == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


# ======================================================================= SFT
@dataclass
class SFTConfig:
    stage: str = "full"  # "projector" | "encoder+projector" | "full"
    think: bool = False  # MF-Think cold start
    epochs: int = 1
    batch_size: int = 1
    grad_accum: int = 8
    lr: float = 1e-5
    weight_decay: float = 0.0
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    log_every: int = 10
    save_dir: str | None = None
    save_every: int = 0


def apply_stage(model: MusicFlamingoForConditionalGeneration, stage: str):
    if stage == "projector":
        model.freeze(audio_tower=True, projector=False, language_model=True)
    elif stage == "encoder+projector":
        model.freeze(audio_tower=False, projector=False, language_model=True)
    elif stage == "full":
        model.freeze()
    else:
        raise ValueError(stage)


def train_sft(model, processor, dataset: ConversationDataset, cfg: SFTConfig, device="cuda"):
    apply_stage(model, cfg.stage)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=Collator(processor, cfg.think))
    total = cfg.epochs * math.ceil(len(loader) / cfg.grad_accum)
    step, t0, history = 0, time.time(), []
    for _ in range(cfg.epochs):
        for i, batch in enumerate(loader):
            batch = _to(batch, device)
            with _autocast(device):
                loss = model(**batch).loss / cfg.grad_accum
            loss.backward()
            if (i + 1) % cfg.grad_accum == 0 or i + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                for g in opt.param_groups:
                    g["lr"] = cosine_lr(step, total, cfg.warmup_steps, cfg.lr)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                history.append(loss.item() * cfg.grad_accum)
                if step % cfg.log_every == 0:
                    print(f"[sft] step {step}/{total} loss {history[-1]:.4f} ({time.time() - t0:.0f}s)")
                if cfg.save_dir and cfg.save_every and step % cfg.save_every == 0:
                    from .weights import save

                    save(model, f"{cfg.save_dir}/step_{step}")
    if cfg.save_dir:
        from .weights import save

        save(model, cfg.save_dir)
    return history


# ====================================================================== GRPO
@dataclass
class GRPOConfig:
    group_size: int = 5  # G = 5 en el paper
    epochs: int = 1
    lr: float = 1e-6
    beta: float = 0.04  # peso del KL con la política de referencia
    clip_eps: float = 0.2
    num_iterations: int = 1  # actualizaciones por grupo muestreado (μ en GRPO)
    max_new_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    max_grad_norm: float = 1.0
    log_every: int = 1
    save_dir: str | None = None


def sequence_logprobs(model, batch: dict, completion_mask: torch.Tensor) -> torch.Tensor:
    """log π(token) por token de la completion (B, T-1), 0 fuera de la completion."""
    logits = model(**batch).logits[:, :-1].float()
    targets = batch["input_ids"][:, 1:]
    logp = torch.log_softmax(logits, -1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return logp * completion_mask[:, 1:]


def grpo_loss(logp, old_logp, ref_logp, advantages, mask, clip_eps, beta):
    """Objetivo GRPO (ec. 1 del paper) con estimador k3 del KL (DeepSeekMath)."""
    ratio = torch.exp(logp - old_logp)
    adv = advantages[:, None]
    surrogate = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    kl = torch.exp(ref_logp - logp) - (ref_logp - logp) - 1
    per_token = -(surrogate - beta * kl)
    per_seq = (per_token * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    return per_seq.mean(), kl.detach()


def train_grpo(model, processor, examples: list[dict], cfg: GRPOConfig, device="cuda", think: bool = True):
    """``examples``: dicts con ``audio``, ``question`` y ``answer`` (QA) o ``metadata`` (caption)."""
    model.to(device)
    ref_model = copy.deepcopy(model).eval().requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.99))
    eos = processor.config.eos_token_id
    history = []
    step = 0
    for _ in range(cfg.epochs):
        for ex in examples:
            prompt = processor(to_conversation(ex, with_target=False), add_generation_prompt=True, think=think)
            prompt = _to(prompt, device)
            plen = prompt["input_ids"].shape[1]
            G = cfg.group_size

            # 1) muestrear G respuestas con la política actual
            model.eval()
            seqs = model.generate(**prompt, max_new_tokens=cfg.max_new_tokens, do_sample=True,
                                  temperature=cfg.temperature, top_p=cfg.top_p, num_return_sequences=G)
            completions = seqs[:, plen:]
            texts = processor.batch_decode(completions)
            rewards = torch.tensor([total_reward(t, ex, think) for t in texts], device=device)
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

            # máscara: tokens de completion hasta (e incluido) el primer <|im_end|>
            is_eos = completions == eos
            after_eos = (is_eos.cumsum(-1) - is_eos.long()) > 0
            comp_mask = (~after_eos).float()
            full_mask = torch.cat([torch.zeros(G, plen, device=device), comp_mask], dim=1)
            batch = {
                "input_ids": seqs,
                "attention_mask": torch.cat([prompt["attention_mask"].repeat(G, 1), (~after_eos).long()], 1),
            }
            if "input_features" in prompt:
                batch["input_features"] = prompt["input_features"].repeat(G, 1, 1)
                batch["input_features_mask"] = prompt["input_features_mask"].repeat(G, 1)

            with torch.no_grad(), _autocast(device):
                old_logp = sequence_logprobs(model, batch, full_mask)
                ref_logp = sequence_logprobs(ref_model, batch, full_mask)

            # 2) optimizar el objetivo GRPO
            model.train()
            for _ in range(cfg.num_iterations):
                with _autocast(device):
                    logp = sequence_logprobs(model, batch, full_mask)
                loss, kl = grpo_loss(logp, old_logp, ref_logp, adv, full_mask[:, 1:], cfg.clip_eps, cfg.beta)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1
            history.append({"loss": loss.item(), "reward": rewards.mean().item(),
                            "kl": (kl * full_mask[:, 1:]).sum().item() / full_mask.sum().clamp(min=1).item()})
            if step % cfg.log_every == 0:
                h = history[-1]
                print(f"[grpo] step {step} loss {h['loss']:.4f} reward {h['reward']:.3f} kl {h['kl']:.4f}")
    if cfg.save_dir:
        from .weights import save

        save(model, cfg.save_dir)
    return history
