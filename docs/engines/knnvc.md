# Engine: knnvc
<!-- agent-hint
covers: the knnvc engine: architecture, config keys, models, licence, examples
verify: python scripts/check_engine_page.py knnvc
-->

**Family:** kNN feature-swap
**Sample rate:** 16 kHz
**WER:** [demo/VERIFICATION.md](../../demo/VERIFICATION.md)
**INT8:** `quantized=True`; [QUANTS.md](../QUANTS.md) gives the fp32 and INT8 WER
**License:** MIT
**Model:** [OpenVoiceOS-Model-Exports/knn-vc](https://huggingface.co/OpenVoiceOS-Model-Exports/knn-vc)

---

## Overview

kNN-VC (Baas et al., Interspeech 2023) performs zero-shot any-to-any voice
conversion. It extracts WavLM-Large layer-6 features from source and reference
audio, replaces each source frame with the k-nearest-neighbour average from the
reference feature set (L2 distance), then vocoders the matched features back to
waveform with HiFi-GAN. The kNN step is pure numpy, with no ONNX at match
time.

## How it works

1. **WavLM-Large encoder** (layer 6, `wavlm_layer6.onnx`): 16 kHz audio →
   1024-dim feature frames at 50 Hz.
2. **L2-kNN matching** (pure numpy): replaces each source frame with the
   average of its k nearest reference frames by L2 distance.
3. **HiFi-GAN vocoder** (`hifigan_knnvc.onnx`): matched features → waveform.

## Config / params

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `quantized` | `bool` | `False` | Load INT8 `*_q8.onnx` models. |
| `k` | `int` | `4` | Number of nearest neighbours to average. Higher values smooth the conversion; lower values preserve more source characteristics. |

## Model and license

**MIT.**


## Sample rate

**16 kHz.**

## INT8 note

`quantized=True` loads the smaller INT8 models.
See [QUANTS.md](../QUANTS.md) for the WER comparison.

## WER

The word error rate of each demo clip is in [demo/VERIFICATION.md](../../demo/VERIFICATION.md). `demo/verify_demos.py` writes that page with faster-whisper `base.en`.

## CLI example

```bash
voiceclonnx clone --engine knnvc \
             --audio source.wav \
             --voice reference.wav \
             --out out.wav
```

## Python example

```python
from voiceclonnx import VoiceCloner

cloner = VoiceCloner(engine="knnvc")
out = cloner.clone_voice("source.wav", "reference.wav", "out.wav")
print(cloner.sample_rate)   # 16000

# INT8 models
cloner = VoiceCloner(engine="knnvc", quantized=True)

# More neighbours, smoother conversion
cloner = VoiceCloner(engine="knnvc", k=8)
```

## Troubleshooting

**Noisy kNN matching.** Use a longer reference clip (5-10 s) so the feature
set covers more speaker variation. Increasing `k` also smooths results.

**First run is slow.** WavLM downloads from HF Hub on first
use and is cached in `~/.cache/huggingface/hub`.

## References

- Paper: [Voice Conversion With Just Nearest Neighbours](https://arxiv.org/abs/2305.18975)
- Upstream: [bshall/knn-vc](https://github.com/bshall/knn-vc)

---
[← bicodec](bicodec.md) · [Home](../index.md) · [focalcodec →](focalcodec.md)
