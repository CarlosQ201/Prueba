#!/usr/bin/env python3
"""GRPO con recompensas de formato + precisión (QA) / structured thinking (captions).

  python scripts/train_grpo.py --init ckpt/think --tokenizer ckpt/think/tokenizer.json --data grpo.jsonl --out ckpt/grpo
"""
import argparse

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from music_flamingo.paths import default_device  # noqa: E402

from music_flamingo import ByteTokenizer, HFTokenizer, MusicFlamingoProcessor
from music_flamingo.data import read_jsonl
from music_flamingo.train import GRPOConfig, train_grpo
from music_flamingo.weights import from_pretrained


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-size", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args()
    model = from_pretrained(args.init, dtype=torch.float32 if args.device == "cpu" else torch.bfloat16,
                            device=args.device)
    tok = HFTokenizer(args.tokenizer or args.init) if (args.tokenizer or model.config.text_config.vocab_size > 1000) \
        else ByteTokenizer(model.config)
    proc = MusicFlamingoProcessor(tok, model.config)
    cfg = GRPOConfig(group_size=args.group_size, lr=args.lr, beta=args.beta, max_new_tokens=args.max_new_tokens,
                     save_dir=args.out)
    train_grpo(model, proc, read_jsonl(args.data), cfg, device=args.device)


if __name__ == "__main__":
    main()
