# Engine: rvc
<!-- agent-hint
covers: the rvc engine: architecture, config keys, models, licence, examples
verify: python scripts/check_engine_page.py rvc
-->

**Family:** Any-to-ONE (ContentVec + RMVPE + VITS)
**Sample rate:** 40 kHz by default, or 48 kHz from the voice model metadata
**WER:** [demo/VERIFICATION.md](../../demo/VERIFICATION.md)
**INT8:** available for base models (ContentVec + RMVPE); per-voice model is user-supplied
**License:** MIT (ContentVec) and Apache-2.0 (RMVPE) base models
**Model:** [OpenVoiceOS-Model-Exports/rvc](https://huggingface.co/OpenVoiceOS-Model-Exports/rvc)

---

## Overview

RVC (Retrieval-based Voice Conversion) is an **any-to-ONE** engine: the target
speaker identity is baked into a per-voice voice model trained or fine-tuned
separately. `reference_voice` is **not** a reference audio file. It is the
path to an `.onnx` RVC voice model (local file or HF repo ID).

voiceclonnx hosts the base shared models (ContentVec encoder and RMVPE F0
predictor) at `OpenVoiceOS-Model-Exports/rvc`. The user supplies per-voice
`net_g` synthesizers.

## How it works

1. **ContentVec encoder** (`contentvec_768l12.onnx`): a HuBERT-based content
   encoder fine-tuned for content disentanglement, producing 768-dim content
   features.
2. **RMVPE F0 predictor** (`rmvpe.onnx`): a DeepUnet-based fundamental
   frequency estimator, producing per-frame F0 values.
3. **net_g synthesizer** (per-voice `.onnx`). VITS-based generator that
   synthesizes the waveform from content features and F0, conditioned on the
   speaker baked into the model weights.

The adapter lazy-loads and caches the `net_g` corresponding to each
`reference_voice` path.

## Config / params

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `quantized` | `bool` | `False` | Apply INT8 quantization to the base models (ContentVec + RMVPE). The per-voice `net_g` is user-supplied and unaffected. |
| `default_model` | `str` | `None` | Voice model (local path or HF repo ID) used when `reference_voice` is empty. |
| `sample_rate` | `int` | `40000` | Output rate when the voice model metadata does not give one. |
| `speaker_id` | `int` | `0` | Speaker index for a multi-speaker voice model. |
| `f0_up_key` | `int` | `0` | Pitch shift in semitones, applied to F0 before synthesis. |

## Model and license

The base models are `contentvec_768l12.onnx` and `rmvpe.onnx`, with
the INT8 files `contentvec_768l12_q8.onnx` and `rmvpe_q8.onnx`.

| Model | Upstream licence |
|-------|------------------|
| ContentVec | MIT ([auspicious3000/contentvec](https://github.com/auspicious3000/contentvec/blob/main/LICENSE)) |
| RMVPE | Apache-2.0 ([Dream-High/RMVPE](https://github.com/Dream-High/RMVPE/blob/main/LICENSE)) |

The checkpoints come from [Politrees/RVC_resources](https://huggingface.co/Politrees/RVC_resources), whose card gives `mit`.

Per-voice `.onnx` models are user-supplied (community `.pth` models
converted to ONNX, see below).

## Sample rate

**40 kHz** (v2-40k models) or **48 kHz** (v2-48k models). The adapter reads the rate
from the voice model metadata. When the metadata has no rate, it uses `sample_rate`.

## INT8 note

`quantized=True` applies to the shared base models only (ContentVec + RMVPE).
The per-voice `net_g` model is supplied by the user and is not quantized by
voiceclonnx. See [QUANTS.md](../QUANTS.md).

## WER

The word error rate of each demo clip is in [demo/VERIFICATION.md](../../demo/VERIFICATION.md). `demo/verify_demos.py` writes that page with faster-whisper `base.en`.

## CLI example

```bash
# reference_voice = path to an RVC .onnx voice model, NOT an audio file
voiceclonnx clone --engine rvc \
             --audio source.wav \
             --voice /path/to/myvoice.onnx \
             --out converted.wav
```

## Python example

```python
from voiceclonnx import VoiceCloner

# reference_voice = path to RVC .onnx model or HF repo ID
cloner = VoiceCloner(engine="rvc")
out = cloner.clone_voice("source.wav", "/path/to/myvoice.onnx", "out.wav")
print(cloner.sample_rate)   # 40000 or 48000 depending on model

# HF repo ID with a specific file
out = cloner.clone_voice("source.wav", "ozada/onnx_rvc::woman_1.onnx", "out.wav")
```

## Converting a community voice model to ONNX

Community RVC models are typically distributed as `.pth` files. Convert to ONNX:

```bash
python -m conversion.convert_rvc_model myvoice.pth myvoice.onnx \
    --parity-report myvoice_parity.json
```

The helper embeds `sample_rate` in the ONNX model metadata for automatic
40k/48k detection.

## Troubleshooting

**`reference_voice` is a WAV file.** RVC is any-to-ONE, so `reference_voice`
must be a path to an `.onnx` voice model, not audio. Use a different engine
(for example `facodec` or `knnvc`) for any-to-any conversion from a
reference audio clip.

**Output intelligibility varies widely.** WER depends on the quality of the
per-voice model. Community models range from excellent to poor. Test with
`demo/verify_demos.py` to measure WER on your specific model.

**First run is slow.** The base models download from HF Hub
on first use and are cached in `~/.cache/huggingface/hub`.

## References

- Upstream: [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)

---
[← lscodec](lscodec.md) · [Home](../index.md)
