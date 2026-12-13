# Engine: chatterbox
<!-- agent-hint
covers: the chatterbox engine: architecture, config keys, models, licence, examples
verify: python scripts/check_engine_page.py chatterbox
-->

**Family:** AR codec-LM
**Sample rate:** 24 kHz
**WER:** [demo/VERIFICATION.md](../../demo/VERIFICATION.md)
**INT8:** `quantized=True`; [QUANTS.md](../QUANTS.md) gives the fp32 and INT8 WER
**License:** MIT ([upstream LICENSE](https://github.com/resemble-ai/chatterbox/blob/master/LICENSE))
**Model:** [OpenVoiceOS-Model-Exports/chatterbox](https://huggingface.co/OpenVoiceOS-Model-Exports/chatterbox), exported from [onnx-community/chatterbox-onnx](https://huggingface.co/onnx-community/chatterbox-onnx)

---

## Overview

Chatterbox (Resemble AI) is an autoregressive codec language model for TTS.
voiceclonnx uses only its voice-conversion path: the speech encoder and the
conditional decoder. The language model, the tokenizer and the text
conditioning path do not run, so there is no token generation loop.

## How it works

1. **Speech encoder** (`speech_encoder.onnx`): runs on the source and the
   reference audio at 24 kHz. It gives the prompt tokens and the speaker
   conditioning tensors.
2. The adapter joins the source prompt tokens to the reference prompt tokens.
3. **Conditional decoder** (`conditional_decoder.onnx`): one pass from the
   tokens and the reference speaker tensors to a 24 kHz waveform.

## Config / params

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `quantized` | `bool` | `False` | When `True`, loads INT8 variants (`*_q8.onnx`). WER in [QUANTS.md](../QUANTS.md). |
| `exaggeration` | `float` | `0.6` | Stored, but has no effect: the conditional decoder has no input for it. |
| `providers` | `list[str]` | `None` | CPU when `None`. onnxruntime execution providers. |

## Model and license

| File | Source | License |
|------|--------|---------|
| `speech_encoder.onnx` | [OpenVoiceOS-Model-Exports/chatterbox](https://huggingface.co/OpenVoiceOS-Model-Exports/chatterbox) | MIT |
| `conditional_decoder.onnx` | same | MIT |

The upstream [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox/blob/master/LICENSE) repository and the [onnx-community/chatterbox-onnx](https://huggingface.co/onnx-community/chatterbox-onnx) card both give the MIT licence. The `OpenVoiceOS-Model-Exports/chatterbox` card gives `apache-2.0`, which does not agree with upstream.

The fp32 and the INT8 models both download from `OpenVoiceOS-Model-Exports/chatterbox` at a
pinned revision.

Models download automatically on first use via `huggingface_hub`.

## Sample rate

**24 kHz.**

## INT8 note

Upstream `onnx-community/chatterbox-onnx` ships fp32 only. voiceclonnx
quantizes the INT8 models and hosts them at `OpenVoiceOS-Model-Exports/chatterbox`. `quantized=True` loads
them. [QUANTS.md](../QUANTS.md) gives their WER.

## WER

The word error rate of each demo clip is in [demo/VERIFICATION.md](../../demo/VERIFICATION.md). `demo/verify_demos.py` writes that page with faster-whisper `base.en`.

## CLI example

```bash
voiceclonnx clone --engine chatterbox \
             --audio source.wav \
             --voice reference.wav \
             --out out.wav
```

## Python example

```python
from voiceclonnx import VoiceCloner

cloner = VoiceCloner(engine="chatterbox")
out = cloner.clone_voice("source.wav", "reference.wav", "out.wav")
print(cloner.sample_rate)   # 24000
```

## Troubleshooting

**Slow on CPU.** Pass `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`,
with `onnxruntime-gpu` installed, to run on a GPU.

---
[← openvoice](openvoice.md) · [Home](../index.md) · [triaan →](triaan.md)
