# voiceclonnx documentation
<!-- agent-hint
covers: reading order, quickstart, engine families, install extras, weight licences
verify: python scripts/check_doc_example.py docs/index.md
-->

voiceclonnx changes the voice in a speech file to the voice of a reference speaker, with 10 ONNX engines behind one API and no PyTorch at runtime.

## Quickstart

```bash
pip install voiceclonnx
```

```python
from pathlib import Path
from urllib.request import urlretrieve

from voiceclonnx import VoiceCloner
from voiceclonnx.engines.base import ENGINE_REGISTRY

clips = "https://raw.githubusercontent.com/TigreGotico/voiceclonnx/0078dec/demo/"
source, _ = urlretrieve(clips + "source.wav")
reference, _ = urlretrieve(clips + "reference_aria.wav")

print(sorted(ENGINE_REGISTRY))
cloner = VoiceCloner(engine="knnvc")
out = cloner.clone_voice(source, reference, "out.wav")
print(Path(out).name, cloner.sample_rate)
```

```text
['bicodec', 'chatterbox', 'cosyvoice', 'facodec', 'focalcodec', 'knnvc', 'lscodec', 'openvoice', 'rvc', 'triaan']
out.wav 16000
```

## Pages

| Page | Contents |
|------|----------|
| [api.md](api.md) | `VoiceCloner`, `VoiceClonerBase`, `EngineEntry`, the registry functions |
| [QUANTS.md](QUANTS.md) | fp32 and INT8 WER for each engine |
| [converting.md](converting.md) | Export, parity check, quantization and upload of a new engine |
| [engines/facodec.md](engines/facodec.md) | One page for each engine, from facodec to rvc |
| [../demo/README.md](../demo/README.md) | Every engine on the same two voices, as audio players |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | How to contribute |

## Install extras

| Command | Gives |
|---------|-------|
| `pip install voiceclonnx` | All 10 engines: `numpy`, `onnxruntime`, `scipy`, `soundfile`, `huggingface_hub` |
| `pip install "voiceclonnx[bench]"` | Demo and benchmark tools: `faster-whisper`, `edge-tts` |
| `uv pip install -e ".[convert]"` | The export toolchain, from a checkout: `torch`, `onnx`, `transformers`, `librosa` |
| `uv pip install -e ".[test]"` | The test suite, from a checkout |

The wheel holds only the `voiceclonnx` package. The `conversion/`, `demo/` and `tests/` directories are in the repository only.

## Engine families

### kNN feature swap: `knnvc`, `focalcodec`

The encoder turns the source and the reference into feature frames. numpy replaces each source frame with the mean of its nearest reference frames. A vocoder turns the matched frames into audio.

- `knnvc`: WavLM-Large layer 6, L2 distance, HiFi-GAN vocoder.
- `focalcodec`: WavLM encoder, cosine distance, Vocos ISTFT vocoder.

### Factorized codec: `facodec`, `bicodec`

The codec splits speech into separate parts, for example content and timbre. The engine takes the speaker part from the reference and decodes. There is no token generation loop.

- `facodec`: the NaturalSpeech 3 codec, with prosody, content, timbre and acoustic-detail parts.
- `bicodec`: the SparkTTS codec. Semantic tokens hold the content and global tokens hold the speaker. Its weights are CC BY-NC-SA 4.0, for non-commercial use only.

### Flow matching and tone-color transfer: `cosyvoice`, `openvoice`

- `cosyvoice`: CosyVoice. Content tokens and a speaker embedding go to a flow-matching decoder (ODE steps), then a HiFi-GAN vocoder. numpy does the STFT and the ISTFT.
- `openvoice`: OpenVoice v2. A reference encoder gives a tone-color embedding, and a VITS-style converter with a built-in HiFi-GAN gives the waveform.

### Attention normalization: `triaan`

- `triaan`: TriAAN-VC. A CPC encoder, a Triple Adaptive Attention Normalization decoder and a ParallelWaveGAN vocoder.

### Codec LM, voice-conversion path: `chatterbox`

- `chatterbox`: Chatterbox from Resemble AI. voiceclonnx runs only the speech encoder and the conditional decoder. The language model and the tokenizer do not run.

### Speaker-decoupled codec: `lscodec`

- `lscodec`: LSCodec. Its content tokens carry no speaker, so the vocoder adds the reference speaker. One codebook, a numpy VQ step and a WavLM-prompted vocoder at 24 kHz.

### Any-to-one: `rvc`

- `rvc`: RVC. The target speaker is in a voice model, so `reference_voice` is a path to an `.onnx` voice model or an HF repo ID, not an audio file. The ContentVec and RMVPE base models download from `OpenVoiceOS-Model-Exports/rvc`. The output rate is 40 or 48 kHz, from the voice model.

## Weight licences

Each engine downloads its ONNX models from a public `OpenVoiceOS-Model-Exports/<engine>` repo on Hugging Face, at a pinned revision. Three engines use another repo name: `openvoice` uses `OpenVoiceOS-Model-Exports/openvoice-v2`, `knnvc` uses `OpenVoiceOS-Model-Exports/knn-vc` and `triaan` uses `OpenVoiceOS-Model-Exports/triaan-vc`. The `license` field of each repo card names the upstream weight licence. The repos hold no upstream LICENSE file. `OpenVoiceOS-Model-Exports/cosyvoice` has no card and no `license` field. Whether a licence fits a use case is the user's decision. [converting.md](converting.md#weight-license-policy-publish-with-the-license-stated) gives the policy.

| Engine | Upstream licence | Upstream source |
|--------|------------------|-----------------|
| `bicodec` | CC BY-NC-SA 4.0 | [SparkAudio/Spark-TTS-0.5B](https://huggingface.co/SparkAudio/Spark-TTS-0.5B) card |
| `chatterbox` | MIT | [resemble-ai/chatterbox LICENSE](https://github.com/resemble-ai/chatterbox/blob/master/LICENSE) |
| `cosyvoice` | Apache-2.0 | [FunAudioLLM/CosyVoice-300M](https://huggingface.co/FunAudioLLM/CosyVoice-300M) card |
| `facodec` | Apache-2.0 | [amphion/naturalspeech3_facodec](https://huggingface.co/amphion/naturalspeech3_facodec) card |
| `focalcodec` | Apache-2.0 | [lucadellalib/focalcodec LICENSE](https://github.com/lucadellalib/focalcodec/blob/main/LICENSE) |
| `knnvc` | MIT | [bshall/knn-vc LICENSE](https://github.com/bshall/knn-vc/blob/master/LICENSE) |
| `lscodec` | MIT | [X-LANCE/LSCodec-Inference LICENSE](https://github.com/X-LANCE/LSCodec-Inference/blob/main/LICENSE) |
| `openvoice` | MIT | [myshell-ai/OpenVoice LICENSE](https://github.com/myshell-ai/OpenVoice/blob/main/LICENSE) |
| `rvc` | MIT (ContentVec), Apache-2.0 (RMVPE) | [contentvec LICENSE](https://github.com/auspicious3000/contentvec/blob/main/LICENSE), [RMVPE LICENSE](https://github.com/Dream-High/RMVPE/blob/main/LICENSE) |
| `triaan` | MIT | [winddori2002/TriAAN-VC LICENSE](https://github.com/winddori2002/TriAAN-VC/blob/main/LICENSE) |
