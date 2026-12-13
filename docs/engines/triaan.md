# Engine: triaan
<!-- agent-hint
covers: the triaan engine: architecture, config keys, models, licence, examples
verify: python scripts/check_engine_page.py triaan
-->

**Family:** Attention normalization (Triple Adaptive Attention Normalization)
**Sample rate:** 16 kHz
**WER:** [demo/VERIFICATION.md](../../demo/VERIFICATION.md)
**INT8:** `quantized=True`; [QUANTS.md](../QUANTS.md) gives the fp32 and INT8 WER
**License:** MIT
**Model:** [OpenVoiceOS-Model-Exports/triaan-vc](https://huggingface.co/OpenVoiceOS-Model-Exports/triaan-vc)

---

## Overview

TriAAN-VC (ICASSP 2023) performs any-to-any voice conversion using Triple
Adaptive Attention Normalization: a fusion of time-wise, channel-wise, and
global adaptive normalization, combined with a CPC encoder and a
ParallelWaveGAN vocoder. Each inference call uses three ONNX components.

## How it works

1. **CPC encoder** (`cpc_encoder.onnx`): a 5-layer strided Conv1d (160x
   downsample, 16 kHz to 100 Hz) with a single LSTM layer, producing 256-dim
   content features.
   Architecture from [facebookresearch/CPC_audio](https://github.com/facebookresearch/CPC_audio).
2. **TriAAN-VC decoder** (`triaan_vc.onnx`): a ContentEncoder and
   SpeakerEncoder (with skip connections), a bidirectional GRU fusion, a
   TriAANBlock decoder, and a PostNet. It combines:
   - **TAN** (Time-wise Adaptive Normalization): time-domain cross-attention on speaker features
   - **CAN** (Channel-wise Adaptive Normalization): channel-domain cross-attention
   - **GLAN** (Global Adaptive Normalization): global self-attention pooling
3. **ParallelWaveGAN vocoder** (`pwg_vocoder.onnx`): a WaveNet-style vocoder
   trained on VCTK, converting a mel spectrogram to a 16 kHz waveform.

## Config / params

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `quantized` | `bool` | `False` | Load INT8 `*_q8.onnx` models. |
| `model_dir` | `str \| None` | `None` | Load the model files from this local directory. The Hub is not called, and a missing file raises `FileNotFoundError`. |

## Model and license

**MIT.**

| File | Variant |
|------|---------|
| `cpc_encoder.onnx` | fp32 |
| `cpc_encoder_q8.onnx` | INT8 |
| `triaan_vc.onnx` | fp32 |
| `triaan_vc_q8.onnx` | INT8 |
| `pwg_vocoder.onnx` | fp32 |
| `pwg_vocoder_q8.onnx` | INT8 |

## Sample rate

**16 kHz.**

## INT8 note

`quantized=True` loads the smaller INT8 models. See [QUANTS.md](../QUANTS.md).

## WER

The word error rate of each demo clip is in [demo/VERIFICATION.md](../../demo/VERIFICATION.md). `demo/verify_demos.py` writes that page with faster-whisper `base.en`.

## CLI example

```bash
voiceclonnx clone --engine triaan \
             --audio source.wav \
             --voice reference.wav \
             --out out.wav
```

## Python example

```python
from voiceclonnx import VoiceCloner

vc = VoiceCloner(engine="triaan")
out = vc.clone_voice("source.wav", "reference.wav", "out.wav")
print(vc.sample_rate)   # 16000

# INT8 models
vc = VoiceCloner(engine="triaan", quantized=True)
```

## Troubleshooting

**Output timbre not transferring.** The TriAANBlock decoder relies on
speaker features from the reference. Use a clean reference clip that is at
least 3 seconds long.

**First run is slow.** Models download from HF Hub on first use and are
cached in `~/.cache/huggingface/hub`.

## References

- Paper: [TriAAN-VC: Triple Adaptive Attention Normalization for Any-to-Any Voice Conversion](https://arxiv.org/abs/2303.09057)

---
[← chatterbox](chatterbox.md) · [Home](../index.md) · [cosyvoice →](cosyvoice.md)
