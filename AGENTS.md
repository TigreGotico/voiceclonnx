# AGENTS.md
<!-- agent-hint
covers: repo map, setup, test commands, rules that the code enforces
verify: python -c "import pathlib; [pathlib.Path(p).stat() for p in ('voiceclonnx/cloner.py', 'voiceclonnx/engines/base.py', 'conversion/export_base.py', 'demo/verify_demos.py', 'scripts/render_quants.py', 'scripts/check_doc_example.py', 'scripts/check_engine_page.py')]"
-->

voiceclonnx converts speech to speech with 10 ONNX engines behind one facade, `VoiceCloner`. The runtime has no PyTorch.

## Repo map

| Path | Contents |
|------|----------|
| `voiceclonnx/cloner.py` | `VoiceCloner`, the public facade. The default engine is `chatterbox`. |
| `voiceclonnx/engines/base.py` | `VoiceClonerBase`, `EngineEntry`, `ENGINE_REGISTRY`, `register_engine`, `get_engine` |
| `voiceclonnx/engines/<engine>.py` | One adapter for each engine. Each pins its Hugging Face repo revision in `_HF_REVISION`. |
| `voiceclonnx/audio.py` | WAV read and write. The output is 16-bit PCM. |
| `conversion/` | Export, parity, quantization and upload scripts. Not in the wheel. |
| `demo/` | Demo clips, `verify_demos.py` (writes `VERIFICATION.md`), `compare_quants.py` (writes `quants.json`) |
| `scripts/render_quants.py` | Writes `docs/QUANTS.md` from `demo/quants.json` |
| `scripts/check_doc_example.py` | Runs the example of a docs page and compares its output |
| `scripts/check_engine_page.py` | Compares an engine page with its adapter |

## Setup and tests

```bash
uv venv && uv pip install -e ".[test]"
.venv/bin/python -m pytest tests
python scripts/render_quants.py --check
```

CI runs `tests/` on Python 3.11, 3.12 and 3.13.

## Rules

- A new engine subclasses `VoiceClonerBase`, calls `register_engine`, and is imported in `voiceclonnx/__init__.py`.
- An engine downloads its models from Hugging Face at a pinned revision.
- `docs/QUANTS.md` is generated. Change `demo/quants.json` or the generator, not the page.
- A number in the docs comes from a committed result file: `demo/VERIFICATION.md`, `demo/quants.json` or `demo/SPEAKER_SIMILARITY.md`.
