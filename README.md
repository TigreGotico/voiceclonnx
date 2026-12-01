# voiceclonnx
<!-- agent-hint
covers: what voiceclonnx does, install, one quickstart, links into docs/
verify: python scripts/check_doc_example.py README.md
-->

![PyPI](https://img.shields.io/pypi/v/voiceclonnx)
![Python](https://img.shields.io/pypi/pyversions/voiceclonnx)
![License](https://img.shields.io/pypi/l/voiceclonnx)

voiceclonnx changes the voice in a speech file to the voice of a reference speaker. It has 10 engines behind one API. Every engine runs on ONNX Runtime, with no PyTorch at runtime.

voiceclonnx converts audio to audio. Text-to-speech is out of scope.

## Install

```bash
pip install voiceclonnx
```

One install gives all 10 engines. The runtime dependencies are `numpy`, `onnxruntime`, `scipy`, `soundfile` and `huggingface_hub`. Each engine downloads its ONNX models from Hugging Face on first use, at a pinned revision.

## Quickstart

```python
from urllib.request import urlretrieve

import soundfile as sf
from voiceclonnx import VoiceCloner

clips = "https://raw.githubusercontent.com/TigreGotico/voiceclonnx/0078dec/demo/"
source, _ = urlretrieve(clips + "source.wav")
reference, _ = urlretrieve(clips + "reference_aria.wav")

cloner = VoiceCloner(engine="facodec")
out = cloner.clone_voice(source, reference, "out.wav")
info = sf.info(out)
print(cloner.engine, cloner.sample_rate, info.samplerate, info.channels)
```

```text
facodec 16000 16000 1
```

`out.wav` holds the words of `source.wav` in the voice of `reference_aria.wav`. To hear every engine on the same two voices with no install, open [demo/README.md](demo/README.md).

The same conversion from the command line:

```bash
voiceclonnx clone --engine facodec --audio source.wav --voice reference.wav --out out.wav
voiceclonnx list
```

## Engines

| Engine | Family | Output rate | Weights licence |
|--------|--------|-------------|-----------------|
| [`bicodec`](docs/engines/bicodec.md) | Factorized codec | 16 kHz | CC BY-NC-SA 4.0 |
| [`chatterbox`](docs/engines/chatterbox.md) | Codec LM, VC path only | 24 kHz | MIT |
| [`cosyvoice`](docs/engines/cosyvoice.md) | Flow matching | 22.05 kHz | Apache-2.0 |
| [`facodec`](docs/engines/facodec.md) | Factorized codec | 16 kHz | Apache-2.0 |
| [`focalcodec`](docs/engines/focalcodec.md) | kNN feature swap | 16 kHz | Apache-2.0 |
| [`knnvc`](docs/engines/knnvc.md) | kNN feature swap | 16 kHz | MIT |
| [`lscodec`](docs/engines/lscodec.md) | Speaker-decoupled codec | 24 kHz | MIT |
| [`openvoice`](docs/engines/openvoice.md) | Tone-color transfer | 22.05 kHz | MIT |
| [`rvc`](docs/engines/rvc.md) | Any-to-one (voice model) | 40 or 48 kHz | MIT and Apache-2.0 (base models) |
| [`triaan`](docs/engines/triaan.md) | Attention normalization | 16 kHz | MIT |

`bicodec` weights are non-commercial. `rvc` takes a voice model (`.onnx`) as the reference, not an audio clip.

The word error rate and the speaker similarity of each engine are in [demo/VERIFICATION.md](demo/VERIFICATION.md) and [demo/SPEAKER_SIMILARITY.md](demo/SPEAKER_SIMILARITY.md). The fp32 and INT8 WER are in [docs/QUANTS.md](docs/QUANTS.md).

## Documentation

| Page | Contents |
|------|----------|
| [docs/index.md](docs/index.md) | Start here: engine families, install extras, navigation |
| [docs/api.md](docs/api.md) | `VoiceCloner`, `VoiceClonerBase`, the engine registry |
| [docs/engines/](docs/engines/) | One page for each engine: configuration, models, examples |
| [docs/QUANTS.md](docs/QUANTS.md) | fp32 and INT8 WER for each engine |
| [docs/converting.md](docs/converting.md) | Export, parity check, quantization and upload of a new engine |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute |

## License

The code is Apache-2.0 ([LICENSE](LICENSE)). The model weights keep their upstream licences, as the table above gives.
