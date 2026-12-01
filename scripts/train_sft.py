#!/usr/bin/env python3
"""SFT (MF-Skills) o cold-start de razonamiento (MF-Think, --think).

  python scripts/train_sft.py --init nvidia/music-flamingo-2601-hf --data mf_skills.jsonl --out ckpt/sft
  python scripts/train_sft.py --init ckpt/sft --data mf_think.jsonl --think --out ckpt/think
  python scripts/train_sft.py --preset tiny --data ejemplo.jsonl --out ckpt/tiny --device cpu
"""
import argparse

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from music_flamingo.paths import default_device  # noqa: E402

from music_flamingo import PRESETS, ByteTokenizer, HFTokenizer, MusicFlamingoForConditionalGeneration, MusicFlamingoProcessor
from music_flamingo.data import ConversationDataset
from music_flamingo.train import SFTConfig, train_sft
from music_flamingo.weights import from_pretrained


def build(args):
    if args.preset:
        cfg = PRESETS[args.preset]()
        model = MusicFlamingoForConditionalGeneration(cfg)
        tok = ByteTokenizer(cfg) if args.preset == "tiny" else HFTokenizer(args.tokenizer)
    else:
        model = from_pretrained(args.init, dtype=torch.float32 if args.device == "cpu" else torch.bfloat16,
                                device=args.device)
        tok = HFTokenizer(args.tokenizer or args.init)
    return model, MusicFlamingoProcessor(tok, model.config)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", help="checkpoint inicial (carpeta o repo)")
    ap.add_argument("--preset", choices=list(PRESETS), help="entrenar desde cero con una arquitectura")
    ap.add_argument("--tokenizer", help="ruta a tokenizer.json (si no está en --init)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="full", choices=["projector", "encoder+projector", "full"])
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args()
    model, proc = build(args)
    ds = ConversationDataset.from_jsonl(args.data, think=args.think)
    cfg = SFTConfig(stage=args.stage, think=args.think, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                    grad_accum=args.grad_accum, save_dir=args.out, gradient_checkpointing=args.device != "cpu")
    train_sft(model, proc, ds, cfg, device=args.device)


if __name__ == "__main__":
    main()
