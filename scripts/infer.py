#!/usr/bin/env python3
"""Inferencia: "escucha" una canción y responde.

  python scripts/infer.py --model nvidia/music-flamingo-2601-hf --audio cancion.mp3 \
      --prompt "Describe this track in full detail: genre, tempo, key, instruments, mood."

  --think  activa el modo razonamiento (<think>...</think><answer>...</answer>).
"""
import argparse

import torch

from music_flamingo import HFTokenizer, MusicFlamingoProcessor
from music_flamingo.weights import from_pretrained


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia/music-flamingo-2601-hf", help="carpeta local o repo del Hub")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--prompt", default="Describe this track in full detail - tell me the genre, tempo, and key, "
                    "then dive into the instruments, production style, and overall mood it creates.")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    model = from_pretrained(args.model, dtype=dtype, device=args.device)
    from pathlib import Path
    tok_path = args.model if Path(args.model).exists() else __import__("huggingface_hub").snapshot_download(
        args.model, allow_patterns=["tokenizer.json"])
    proc = MusicFlamingoProcessor(HFTokenizer(tok_path), model.config)

    conv = [{"role": "user", "content": [{"type": "text", "text": args.prompt}, {"type": "audio", "audio": args.audio}]}]
    inputs = {k: v.to(args.device) for k, v in proc(conv, think=args.think).items()}
    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=args.temperature > 0,
                         temperature=args.temperature, top_p=args.top_p)
    print(proc.decode(out[0, inputs["input_ids"].shape[1]:]))


if __name__ == "__main__":
    main()
