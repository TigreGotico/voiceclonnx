# Engine: focalcodec
<!-- agent-hint
covers: the focalcodec engine: architecture, config keys, models, licence, examples
verify: python scripts/check_engine_page.py focalcodec
-->

**Family:** kNN feature-swap
**Sample rate:** 16 kHz
**WER:** [demo/VERIFICATION.md](../../demo/VERIFICATION.md)
**INT8:** `quantized=True`; [QUANTS.md](../QUANTS.md) gives the fp32 and INT8 WER
**License:** Apache-2.0
**Model:** [OpenVoiceOS-Model-Exports/focalcodec](https://huggingface.co/OpenVoiceOS-Model-Exports/focalcodec)

---

## Overview

FocalCodec (Della Libera et al., NeurIPS 2025) performs zero-shot any-to-any
voice conversion using a kNN feature-space swap on continuous pre-quantization
features from the WavLM encoder. There is no discrete tokenization during
VC: all operations happen in continuous feature space before the
quantizer.

## How it works

1. **WavLM encoder** (inside FocalCodec): 16 kHz audio to 1024-dim feature
   frames at 50 Hz.
2. **kNN cosine matching** (pure numpy): replaces each source feature frame
   with the weighted mean of its k nearest reference frames (cosine
   distance).
3. **Vocos backbone + proj**: maps matched 1024-dim features to STFT
   coefficients (n_fft+2 dim).
4. **numpy ISTFT**: a Hann-window overlap-add vocoder, needing no ONNX.

No separate speaker encoder required.

## Config / params

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `quantized` | `bool` | `False` | Load INT8 models. WER in [QUANTS.md](../QUANTS.md). |
| `k` | `int` | `4` | Number of nearest neighbours to average in the cosine matching step. |

## Model and license

**Apache-2.0.**


## Sample rate

**16 kHz.**

## INT8 note

**INT8 is not recommended for this engine.** The INT8 WER is higher than the fp32 WER: see [QUANTS.md](../QUANTS.md). Use `quantized=False` (the default) for production.
See [QUANTS.md](../QUANTS.md).

## WER

The word error rate of each demo clip is in [demo/VERIFICATION.md](../../demo/VERIFICATION.md). `demo/verify_demos.py` writes that page with faster-whisper `base.en`.

## CLI example

```bash
voiceclonnx clone --engine focalcodec \
             --audio source.wav \
             --voice reference.wav \
             --out out.wav
```

## Python example

```python
from voiceclonnx import VoiceCloner

cloner = VoiceCloner(engine="focalcodec")
out = cloner.clone_voice("source.wav", "reference.wav", "out.wav")
print(cloner.sample_rate)   # 16000

# More neighbours, smoother conversion at slightly higher compute cost
cloner = VoiceCloner(engine="focalcodec", k=8)
```

## Troubleshooting

**High WER on short clips.** The cosine kNN matching needs a dense
reference feature set. Use reference clips of at least 5 s for best
matching.

**Slow on first run.** The encoder downloads from HF Hub and is
cached in `~/.cache/huggingface/hub`.

## References

- Paper: [FocalCodec: Low-Bitrate Speech Coding via Focal Tokens](https://arxiv.org/abs/2410.23265)

---
[← knnvc](knnvc.md) · [Home](../index.md) · [lscodec →](lscodec.md)
