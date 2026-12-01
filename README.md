# Music Flamingo — réplica open-source

Réplica en PyTorch puro de **Music Flamingo** (NVIDIA, [arXiv:2511.10289](https://arxiv.org/abs/2511.10289)),
un *Large Audio-Language Model* que "escucha" música (canciones completas de hasta 20 min) y responde
en texto: captions detallados con teoría musical, preguntas sobre tonalidad, tempo, acordes, letra,
estructura, instrumentación y contexto cultural, con razonamiento paso a paso (`<think>`).

La réplica es **compatible con los pesos oficiales** (`nvidia/music-flamingo-2601-hf` y
`nvidia/music-flamingo-hf`) e incluye todo el ciclo de vida: inferencia, SFT, cold-start de
razonamiento (MF-Think), GRPO con las recompensas del paper y el pipeline de anotación de datos.

## Arquitectura

```
audio 16 kHz ─► ventanas de 30 s (máx. 40) ─► log-mel 128×3000 ─► AF-Whisper (32 capas, 1280 d)
            ─► avg-pool ×2 (1 token / 40 ms, 750 por ventana) ─► RoTE (tiempo absoluto) ─► MLP ─┐
                                                                                                ├─► Qwen2.5-7B ─► texto
texto ─► tokenizer ─► <|sound_bos|> <sound>×N <|sound_eos|> + prompt ──────────────────────────┘
```

| Componente | Archivo | Detalle |
|---|---|---|
| Audio + log-mel | `music_flamingo/audio.py` | Réplica exacta del `WhisperFeatureExtractor` (128 mels, n_fft 400, hop 160) |
| AF-Whisper | `music_flamingo/encoder.py` | Whisper-large-v3 pre-LN + avg-pool + LayerNorm |
| RoTE | `music_flamingo/rote.py` | Rotary Time Embeddings: rotación con el *timestamp* absoluto (θ = −τ·2π), axial ventana/tiempo |
| Proyector | `music_flamingo/encoder.py` | Linear → GELU → Linear (1280 → 3584) |
| LLM | `music_flamingo/llm.py` | Qwen2.5-7B: GQA 28/4, SwiGLU, RMSNorm, RoPE θ=1e6, KV-cache |
| Modelo | `music_flamingo/model.py` | Fusión de embeddings, pérdida, generación (greedy / top-p / top-k) |
| Processor | `music_flamingo/processor.py` | Plantilla de chat oficial, expansión de tokens de audio, etiquetas solo del asistente |
| Pesos | `music_flamingo/weights.py` | Carga safetensors del Hub / guardado propio |
| Entrenamiento | `music_flamingo/train.py` | SFT por etapas, MF-Think, GRPO (G=5, clip + KL) |
| Recompensas | `music_flamingo/rewards.py` | formato, precisión (QA), *structured thinking* (captions) |
| Datos | `music_flamingo/data_pipeline.py` | Metadatos MIR (tempo, tonalidad, acordes) + prompts de caption/QA/CoT/verificación |

Presets (`music_flamingo/config.py`):

* `music-flamingo-2601` — arquitectura completa, **8.267.215.360 parámetros** (idéntico al checkpoint oficial).
* `music-flamingo-v1` — primera versión (sin RoTE, 10 min de audio).
* `tiny` — ~1M parámetros para experimentar en CPU.

## Fidelidad verificada

`tests/test_parity.py` crea un modelo aleatorio con la implementación oficial de Hugging Face
(`transformers` 5.x), copia sus pesos en la réplica y comprueba:

* logits idénticos (tolerancia 2e-4) con varias ventanas, varios audios y padding, con y sin RoTE;
* generación greedy **idéntica token a token**;
* espectrograma log-mel idéntico al `WhisperFeatureExtractor`.

`tests/test_pipeline.py` entrena el preset `tiny` en CPU y comprueba que aprende a reconocer notas
a partir del audio, que GRPO corre de punta a punta, el guardado/carga y las recompensas.

```bash
pip install -r requirements.txt
pytest tests -q        # 9 pruebas, ~25 s en CPU
```

## Uso

### Inferencia con los pesos oficiales (GPU con ~20 GB en bf16)

```bash
python scripts/infer.py --model nvidia/music-flamingo-2601-hf --audio cancion.mp3
python scripts/infer.py --model nvidia/music-flamingo-2601-hf --audio cancion.mp3 \
    --prompt "Which chord progression does the chorus use?" --think
```

Desde Python:

```python
import torch
from music_flamingo import HFTokenizer, MusicFlamingoProcessor
from music_flamingo.weights import from_pretrained

model = from_pretrained("nvidia/music-flamingo-2601-hf", dtype=torch.bfloat16, device="cuda")
proc = MusicFlamingoProcessor(HFTokenizer("ruta/al/tokenizer.json"), model.config)

conv = [{"role": "user", "content": [
    {"type": "text", "text": "Describe this track: genre, tempo, key, instruments and mood."},
    {"type": "audio", "audio": "cancion.mp3"},
]}]
inputs = {k: v.cuda() for k, v in proc(conv).items()}
out = model.generate(**inputs, max_new_tokens=1024)
print(proc.decode(out[0, inputs["input_ids"].shape[1]:]))
```

### Entrenamiento (receta del paper)

Formato de datos JSONL (ver `examples/ejemplo_mf_skills.jsonl`): QA (`question`/`answer`),
captions (`caption` + `metadata` estructurados) y CoT (`think` + `answer`).

```bash
# 1) alineación audio-texto (solo proyector)
python scripts/train_sft.py --init <af3-o-mf> --data align.jsonl --stage projector --out ckpt/align
# 2) SFT completo sobre MF-Skills
python scripts/train_sft.py --init ckpt/align --tokenizer tokenizer.json --data mf_skills.jsonl --out ckpt/sft
# 3) cold-start de razonamiento con MF-Think
python scripts/train_sft.py --init ckpt/sft --tokenizer tokenizer.json --data mf_think.jsonl --think --out ckpt/think
# 4) GRPO con recompensas de formato + precisión / structured thinking
python scripts/train_grpo.py --init ckpt/think --tokenizer tokenizer.json --data grpo.jsonl --out ckpt/grpo
```

Para experimentar sin GPU: `python scripts/train_sft.py --preset tiny --data datos.jsonl --out ckpt/tiny --device cpu`.

### Generar datos estilo MF-Skills

```python
from music_flamingo.data_pipeline import build_mf_skills_example, add_chain_of_thought
ejemplos = build_mf_skills_example("cancion.mp3", wav, captions_por_segmento, llm=mi_llm)
```

`llm` es cualquier función `str -> str` (modelo local o API). Requiere `librosa` para los metadatos MIR.

## Ejecutar desde el disco externo (Lexar)

Todo puede vivir en la unidad: entorno Python, caché de pip, pesos (~16.5 GB) y checkpoints.
La variable `MF_HOME` indica dónde guardarlo (por defecto, la carpeta del repo).

```bash
# macOS / Linux: copia o clona el repo en la unidad y entra en él
cd /Volumes/Lexar/Prueba              # Linux: /media/$USER/Lexar/Prueba
bash scripts/lexar_setup.sh --download
source mf_env.sh                      # en cada terminal nueva
python scripts/infer.py --audio cancion.mp3
```

```powershell
# Windows (la unidad es p. ej. E:)
cd E:\Prueba
powershell -ExecutionPolicy Bypass -File scripts\lexar_setup.ps1 -Download
. .\mf_env.ps1
python scripts\infer.py --audio cancion.mp3
```

* El dispositivo se elige solo: GPU NVIDIA (`cuda`), Mac con Apple Silicon (`mps`) o CPU.
* El modelo completo necesita unos 17 GB de memoria (GPU o, en Mac, memoria unificada); en CPU es muy lento.
* Formato de la unidad: exFAT sirve para Mac y Windows (el script crea el entorno con `--copies`
  porque exFAT no admite enlaces simbólicos); si solo usas Mac, APFS es más rápido.
* Usa un puerto USB 3.x/USB-C: cargar 16 GB desde la unidad tarda menos de un minuto a ~500 MB/s.

### Pendiente

- [ ] Probar `lexar_setup.sh` / `lexar_setup.ps1` en el Lexar real (aún no se ha ejecutado en la unidad).
- [ ] Inferencia con los pesos oficiales desde el Lexar y medir el tiempo de carga.

## Notas y límites

* Los pesos y datasets oficiales (MF-Skills, MF-Think) están bajo licencias **no comerciales** de NVIDIA;
  este código es independiente, pero usar esos pesos/datos implica aceptar sus licencias.
* Reproducir el entrenamiento original requiere ~128 A100 y millones de ejemplos; aquí se incluye la
  receta completa y ejecutable, no los datos ni el cómputo.
* La RoTE replica la variante del checkpoint publicado (axial ventana/tiempo modulada por el timestamp),
  que es la que hace falta para usar los pesos oficiales.
