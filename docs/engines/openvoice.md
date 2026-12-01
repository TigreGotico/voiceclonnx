# Engine: openvoice
<!-- agent-hint
covers: the openvoice engine: architecture, config keys, models, licence, examples
verify: python scripts/check_engine_page.py openvoice
-->

**Family:** Flow-matching (tone-color transfer)
**Sample rate:** 22050 Hz
**WER:** [demo/VERIFICATION.md](../../demo/VERIFICATION.md)
**INT8:** `quantized=True`; [QUANTS.md](../QUANTS.md) gives the fp32 and INT8 WER
**License:** MIT
**Model:** [voiceclonnx/openvoice-v2](https://huggingface.co/voiceclonnx/openvoice-v2)

---

## Overview

OpenVoice v2 (myshell-ai/OpenVoice) performs tone-color transfer: a reference
encoder extracts a 256-dim tone-color embedding from the reference audio, and a
VITS-style converter applies that tone color to the source waveform.

## How it works

1. **Reference encoder** (`tone_ref_encoder.onnx`): linear magnitude
   spectrogram `(B, T, 513)` to 256-dim tone-color embedding. Runs on both
   source and reference audio.
2. **Converter** (`tone_converter.onnx`): `(spec, spec_lengths, src_tone, tgt_tone)`
   to waveform directly. A full VITS-style flow decoder with the HiFi-GAN
   vocoder embedded in the graph, so there is no separate vocoder step.

Preprocessing is pure numpy (513-bin linear magnitude, `sqrt(Re²+Im²+1e-6)`).

## Config / params

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `quantized` | `bool` | `False` | Load INT8 `*_q8.onnx` models. |

Spectrogram parameters are fixed to the training configuration:

| Parameter | Value |
|-----------|-------|
| Sample rate | 22050 Hz |
| n_mels | 80 |
| n_fft / win_length | 1024 |
| hop_length | 256 |
| f_min | 0 Hz |

## Model and license

**MIT.**


## Sample rate

**22050 Hz.**

## INT8 note

`quantized=True` loads the smaller INT8 models. See [QUANTS.md](../QUANTS.md).

## WER

The word error rate of each demo clip is in [demo/VERIFICATION.md](../../demo/VERIFICATION.md). `demo/verify_demos.py` writes that page with faster-whisper `base.en`.

## CLI example

```bash
voiceclonnx clone --engine openvoice \
             --audio source.wav \
             --voice reference.wav \
             --out out.wav
```

## Python example

```python
from voiceclonnx import VoiceCloner

cloner = VoiceCloner(engine="openvoice")
out = cloner.clone_voice("source.wav", "reference.wav", "out.wav")
print(cloner.sample_rate)   # 22050

# INT8, smaller footprint
cloner = VoiceCloner(engine="openvoice", quantized=True)
```

## Troubleshooting

**First run is slow.** Models download from HF Hub on first use and are
cached in `~/.cache/huggingface/hub`.

## References

- Paper: [OpenVoice: Versatile Instant Voice Cloning](https://arxiv.org/abs/2312.01479)
- Upstream: [myshell-ai/OpenVoice](https://github.com/myshell-ai/OpenVoice)

---
[← facodec](facodec.md) · [Home](../index.md) · [chatterbox →](chatterbox.md)
