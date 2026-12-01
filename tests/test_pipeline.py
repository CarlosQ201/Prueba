"""Pruebas end-to-end en CPU con el preset ``tiny``: procesado, SFT, MF-Think, GRPO, guardado/carga."""
import numpy as np
import torch

from music_flamingo import ByteTokenizer, MusicFlamingoForConditionalGeneration, MusicFlamingoProcessor
from music_flamingo.config import tiny
from music_flamingo.rewards import accuracy_reward, format_reward, structured_thinking_reward, total_reward
from music_flamingo.train import GRPOConfig, SFTConfig, train_grpo, train_sft
from music_flamingo.data import ConversationDataset
from music_flamingo.weights import from_pretrained, save

SR = 16000
NOTES = {"C": 261.63, "G": 392.0, "E": 659.25}


def tone(freq, seconds=2.0):
    t = np.arange(int(SR * seconds)) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def setup():
    torch.manual_seed(0)
    cfg = tiny()
    model = MusicFlamingoForConditionalGeneration(cfg)
    return model, MusicFlamingoProcessor(ByteTokenizer(cfg), cfg)


def test_processor_shapes_and_labels():
    model, proc = setup()
    conv = [{"role": "user", "content": [{"type": "audio", "audio": tone(440, 35)}, {"type": "text", "text": "Note?"}]},
            {"role": "assistant", "content": "A"}]
    b = proc(conv, add_generation_prompt=False, output_labels=True)
    assert b["input_features"].shape == (2, 128, 3000)  # 35 s -> 2 ventanas
    n_audio = (b["input_ids"] == proc.config.audio_token_id).sum().item()
    assert n_audio == 750 + 125  # 30 s -> 750 tokens, 5 s -> 125 tokens (40 ms/token)
    labelled = proc.decode([t for t in b["labels"][0].tolist() if t != -100], skip_special_tokens=True)
    assert labelled == "A"
    out = model(**b)
    assert torch.isfinite(out.loss)


def test_sft_learns_to_listen():
    model, proc = setup()
    data = [{"audio": tone(f), "question": "Which note is played?", "answer": n} for n, f in NOTES.items()] * 4
    hist = train_sft(model, proc, ConversationDataset(data),
                     SFTConfig(lr=1e-3, grad_accum=1, warmup_steps=5, epochs=15, log_every=1000,
                               gradient_checkpointing=False), device="cpu")
    assert np.mean(hist[-6:]) < np.mean(hist[:6]) * 0.5
    model.eval()
    correct = 0
    for n, f in NOTES.items():
        conv = [{"role": "user", "content": [{"type": "audio", "audio": tone(f)}, {"type": "text", "text": "Which note is played?"}]}]
        b = proc(conv)
        out = model.generate(**b, max_new_tokens=4)
        correct += proc.decode(out[0, b["input_ids"].shape[1]:]).strip() == n
    assert correct == 3, "el modelo debería distinguir las notas a partir del audio"


def test_grpo_step_runs():
    model, proc = setup()
    ex = [{"audio": tone(440), "question": "Which note?", "answer": "A"}]
    hist = train_grpo(model, proc, ex, GRPOConfig(group_size=3, max_new_tokens=8, log_every=100), device="cpu")
    assert len(hist) == 1 and np.isfinite(hist[0]["loss"])


def test_save_load_roundtrip(tmp_path):
    model, proc = setup()
    save(model, tmp_path)
    model2 = from_pretrained(str(tmp_path), dtype=torch.float32)
    b = proc([{"role": "user", "content": [{"type": "audio", "audio": tone(330)}, {"type": "text", "text": "hi"}]}])
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(**b).logits, model2(**b).logits)


def test_rewards():
    good = "<think>The melody centres on A, 120 BPM.</think><answer>(B) Rock</answer>"
    assert format_reward(good) == 1.0 and format_reward("Rock") == 0.0
    assert accuracy_reward(good, "(B) Rock") == 1.0
    assert accuracy_reward("<think>x</think><answer>B</answer>", "(B) Rock") == 1.0
    assert accuracy_reward(good, "Jazz") == 0.0
    meta = {"Genre": "Americana", "BPM": 125, "Key": "G minor", "Instruments": "banjo, mandolin"}
    cap = "An Americana ballad in G minor at about 124 BPM with banjo and fingerstyle guitar."
    assert abs(structured_thinking_reward(cap, meta) - (1 + 1 + 1 + 0.5) / 4) < 1e-6
    assert total_reward(f"<think>t</think><answer>{cap}</answer>", {"metadata": meta}) > 1.8
