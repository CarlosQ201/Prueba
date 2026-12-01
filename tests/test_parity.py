"""Paridad numérica con la implementación de referencia de Hugging Face (transformers>=5).

Se crea un modelo pequeño aleatorio en transformers, se copian sus pesos en la réplica y se
comparan logits, features de audio y generación. Se omite si transformers no está instalado.
"""
import numpy as np
import pytest
import torch

tf = pytest.importorskip("transformers")
if not hasattr(tf, "MusicFlamingoForConditionalGeneration"):
    pytest.skip("transformers sin MusicFlamingo", allow_module_level=True)

from music_flamingo import MusicFlamingoForConditionalGeneration, MusicFlamingoConfig
from music_flamingo.audio import extract_features, split_into_windows
from music_flamingo.encoder import feat_extract_output_lengths
from music_flamingo.weights import load_state_dict_into

V, AUD, BOS, EOS = 300, 290, 291, 292


def make_pair(rote=True):
    torch.manual_seed(0)
    a = dict(model_type="audioflamingo3_encoder", hidden_size=64, intermediate_size=128, num_attention_heads=4,
             num_hidden_layers=2, num_mel_bins=128, max_source_positions=1500)
    t = dict(model_type="qwen2", hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
             num_hidden_layers=2, vocab_size=V, tie_word_embeddings=False)
    if rote:
        hf_cfg = tf.MusicFlamingoConfig(audio_config=a, text_config=t, audio_token_id=AUD,
                                        audio_bos_token_id=BOS, audio_eos_token_id=EOS)
        ref = tf.MusicFlamingoForConditionalGeneration(hf_cfg)
    else:
        hf_cfg = tf.AudioFlamingo3Config(audio_config=a, text_config=t, audio_token_id=AUD)
        ref = tf.AudioFlamingo3ForConditionalGeneration(hf_cfg)
    ref.eval()
    cfg = MusicFlamingoConfig.from_hf_config(hf_cfg.to_dict())
    ours = MusicFlamingoForConditionalGeneration(cfg).eval()
    load_state_dict_into(ours, ref.state_dict())
    return ref, ours


def build_inputs(rote=True, seconds=(40.0, 12.0)):
    rng = np.random.default_rng(0)
    feats, masks, ids_list = [], [], []
    for s in seconds:
        wav = rng.standard_normal(int(16000 * s)).astype(np.float32) * 0.1
        f, m = extract_features(split_into_windows(wav, 16000, 30, 1200))
        feats.append(f); masks.append(m)
        n = int(feat_extract_output_lengths(m.sum(-1))[1].sum())
        aud = ([BOS] + [AUD] * n + [EOS]) if rote else [AUD] * n
        ids_list.append([5, 6, 7] + aud + [8, 9, 10, 11])
    L = max(map(len, ids_list))
    ids = torch.full((len(ids_list), L), 0); attn = torch.zeros_like(ids)
    for i, x in enumerate(ids_list):
        ids[i, L - len(x):] = torch.tensor(x); attn[i, L - len(x):] = 1
    return dict(input_ids=ids, attention_mask=attn, input_features=torch.cat(feats), input_features_mask=torch.cat(masks))


@pytest.mark.parametrize("rote", [True, False])
def test_logits_match(rote):
    ref, ours = make_pair(rote)
    inp = build_inputs(rote)
    with torch.no_grad():
        r = ref(**inp).logits
        o = ours(**inp).logits
    valid = inp["attention_mask"].bool()
    torch.testing.assert_close(o[valid], r[valid], atol=2e-4, rtol=1e-3)


def test_generation_matches():
    ref, ours = make_pair(True)
    inp = build_inputs(True, seconds=(35.0,))
    with torch.no_grad():
        r = ref.generate(**inp, max_new_tokens=12, do_sample=False, eos_token_id=None, pad_token_id=0, min_new_tokens=12)
        o = ours.generate(**inp, max_new_tokens=12, eos_token_id=[-1])
    assert torch.equal(r, o)


def test_mel_matches_whisper_feature_extractor():
    fe = tf.WhisperFeatureExtractor(feature_size=128)
    wav = np.random.default_rng(1).standard_normal(16000 * 7).astype(np.float32) * 0.2
    ref = fe(wav, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    f, m = extract_features([wav])
    torch.testing.assert_close(f, ref["input_features"].float(), atol=1e-4, rtol=1e-4)
    assert torch.equal(m, ref["attention_mask"].long())
