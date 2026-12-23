# Converting a voice-conversion model to ONNX
<!-- agent-hint
covers: export, parity check, quantization, upload and adapter steps for a new engine; per-engine export notes
verify: python -c "import pathlib; [pathlib.Path('conversion', f).stat() for f in ('export_base.py', 'parity.py', 'quantize.py', 'push_models.py')]"
-->

This guide covers the full pipeline for adding a new engine:
**export → parity → quantize → push → adapter**.

## Quick recipe

```bash
pip install -e ".[convert]"
python -m conversion.export_<engine> --output-dir /tmp/<engine>-out
python -m conversion.parity --onnx /tmp/<engine>-out/encoder.onnx ...
python -m conversion.quantize /tmp/<engine>-out/encoder.onnx
python -m conversion.push_models /tmp/<engine>-out --dry-run
python -m conversion.push_models /tmp/<engine>-out
```

Then write the adapter (subclass `VoiceClonerBase`), add the auto-import, add
`docs/engines/<engine>.md`, update the engine table in `README.md` and
`docs/index.md`, run `demo/generate_demos.py --engines <engine>` and
`demo/verify_demos.py`.

---

## Contents

| Section | What it covers |
|---------|---------------|
| [0. Prerequisites](#0-prerequisites) | Install `[convert]` extras |
| [1. Export](#1-export) | `conversion/export_<engine>.py` contract |
| [2. Parity check](#2-parity-check) | Tolerance verification vs torch |
| [3. Quantize](#3-quantize) | Produce `*_q8.onnx` INT8 variants |
| [4. Push to HF](#4-push-to-hf) | Upload to `OpenVoiceOS-Model-Exports/<engine>` |
| [5. Write the adapter](#5-write-the-voiceclonnx-adapter) | Subclass + register |
| [Output directory layout](#output-directory-layout) | File naming conventions |
| [Weight-license policy](#weight-license-policy-publish-with-the-license-stated) | Each export is public, with its upstream licence on the card |
| Per-engine appendices | rvc, triaan-vc, focalcodec, facodec, bicodec, chatterbox, cosyvoice |

---

All toolchain scripts live under `conversion/` and require the
`voiceclonnx[convert]` extras group (PyTorch, onnxruntime, transformers, librosa,
huggingface_hub, etc.).  They are never imported by the voiceclonnx runtime.

> **Dependency note:** `torch`, `librosa`, `transformers`, and `onnx` are
> conversion/export-only dependencies.  The inference runtime (`pip install voiceclonnx`)
> requires only `onnxruntime`, `numpy`, `soundfile`, and `huggingface_hub`.

---

## 0. Prerequisites

```bash
pip install -e ".[convert]"
```

The `[convert]` group pulls in `torch`, `onnx`, `onnxruntime`,
`onnxruntime-tools`, and `huggingface_hub`.  No torch is needed at inference
time.

---

## 1. Export

Each engine gets its own `conversion/export_<engine>.py` script.  The script
must follow this contract:

1. Accept `--output-dir` pointing to a local staging directory.
2. Download upstream weights with `huggingface_hub.snapshot_download`: never
   bundle weights in the repo.
3. Call `conversion.export_base.export_model(...)` with opset pinned to 14
   (or per-engine override), dynamic axes for batch and sequence length.
4. Call `conversion.export_base.write_manifest(...)` to write `config.json`.
5. Call `conversion.export_base.write_provenance(...)` with the upstream repo
   URL, upstream ref, and the upstream licence text.
6. Call `parity.py` automatically and fail if tolerances are exceeded.
7. Call `quantize.py` to produce `_q8.onnx` variants.

Quick start using the shared helpers:

```python
from conversion.export_base import OutputLayout, export_model, write_manifest, write_provenance
import torch

layout = OutputLayout.for_engine("my-engine", base_dir=args.output_dir)
layout.makedirs()

# -- define / load your torch module here --
model.eval()
dummy = (torch.zeros(1, 256),)

onnx_path = export_model(
    model=model,
    dummy_inputs=dummy,
    output_path=layout.component_path("encoder.onnx"),
    input_names=["features"],
    output_names=["embedding"],
    dynamic_axes={"features": {0: "batch"}, "embedding": {0: "batch"}},
)

write_manifest(
    layout=layout,
    components={"encoder": "encoder.onnx"},
    sample_rates={"output": 16000},
    metadata={"opset": 14},
)

write_provenance(
    engine_dir=layout.engine_dir,
    upstream_repo_url="https://huggingface.co/my-org/my-model",
    upstream_ref="v1.0.0",
    license_text=open("LICENSE").read(),
)
```

---

## 2. Parity check

The parity harness compares the torch reference path with onnxruntime on the
same inputs.  Run it on the exported model:

```bash
python -m conversion.parity \
    --onnx out/my-engine/encoder.onnx \
    --input-npy data/test_input.npy \
    --ref-npy data/expected_output.npy \
    --report out/my-engine/parity_report.json \
    --max-abs-tol 1e-3 \
    --mean-abs-tol 1e-4
```

Exits 0 on pass, 1 on fail.  The JSON report is stored alongside the model.

Programmatically (inside the export script):

```python
from conversion.parity import compare_outputs, check_tolerance, run_ort

ort_out = run_ort(onnx_path, {"features": dummy_np})
report = compare_outputs(torch_out, ort_out)
check_tolerance(report)          # raises AssertionError on failure
```

Default tolerances are `max_abs ≤ 1e-3` and `mean_abs ≤ 1e-4`.  Override
per-engine by passing explicit values.

---

## 3. Quantize

```bash
python -m conversion.quantize out/my-engine/encoder.onnx
# produces out/my-engine/encoder_q8.onnx
```

Or with a custom output path:

```bash
python -m conversion.quantize out/my-engine/encoder.onnx \
    --output out/my-engine/encoder_q8.onnx
```

Programmatically:

```python
from conversion.quantize import quantize_model

report = quantize_model("out/my-engine/encoder.onnx")
print(report.summary())
```

The report prints original and quantized sizes, size reduction percentage, and
optional latency figures if you pass `benchmark_inputs`.

---

## 4. Push to HF

Upload the finished engine directory to its public per-engine repo `OpenVoiceOS-Model-Exports/<engine>` (auto-created and added to the voiceclonnx HF collection):

```bash
# Dry-run first: prints files without uploading
python -m conversion.push_models out/my-engine \
    --engine my-engine \
    --dry-run

# Actual upload
HF_TOKEN=hf_... python -m conversion.push_models out/my-engine \
    --engine my-engine \
    --message "export: add my-engine ONNX artifacts"
```

The push script creates a public HF repo if the repo does not exist.  Every engine directory
must contain `PROVENANCE.md` and `config.json`; the push script will include
them automatically.

---

## 5. Write the voiceclonnx adapter

Once the ONNX files are on HF, create `voiceclonnx/engines/<engine>.py`:

1. Subclass `VoiceClonerBase` from `voiceclonnx.engines.base`.
2. In `__init__`, download the models via `huggingface_hub.hf_hub_download`
   (or `snapshot_download`) using the per-engine repo `OpenVoiceOS-Model-Exports/<engine>` and the
   subdirectory.
3. Load ONNX sessions with `onnxruntime.InferenceSession`.
4. Implement `clone_voice(audio, reference_voice, out_path)`.
5. Register via `EngineEntry` + `register_engine`.

The adapter must have **zero torch dependency**: onnxruntime and numpy only.

---

## Output directory layout

```
<output_dir>/
  <engine_name>/
    config.json          ← manifest (components, sample rates, metadata)
    PROVENANCE.md        ← upstream lineage + licence
    <component>.onnx     ← full-precision model
    <component>_q8.onnx  ← INT8 quantized variant
    parity_report.json   ← parity check results
```

This mirrors the layout of the public per-engine repo `OpenVoiceOS-Model-Exports/<engine>` on HF Hub.

---

## Per-engine issues

Each supported engine has a dedicated GitHub issue with engine-specific notes:

- [#12 openvoice-v2](https://github.com/TigreGotico/voiceclonnx/issues/12)
- [#13 knn-vc](https://github.com/TigreGotico/voiceclonnx/issues/13)
- [#14 rvc](https://github.com/TigreGotico/voiceclonnx/issues/14)

Follow the contract in this guide; the per-engine issue records any deviations
(e.g. custom opset, extra quantization exclusions, multi-component manifests).

---

## Worked example: openvoice-v2

`conversion/export_openvoice_v2.py` follows the recipe with the following notes:

1. **Upstream API first, reconstructed architecture as fallback.**  The export
   script attempts to load the full `ToneColorConverter` via the upstream
   `openvoice.api` Python package (shipped alongside the HF weights).  If the
   upstream package is not importable (e.g. clean environment), the script falls
   back to a reconstructed reference encoder (6-conv-layer GE2E encoder + GRU +
   linear) and a simplified AdaIN flow converter.  The upstream API path is
   preferred because it matches the exact trained checkpoint.

2. **Two-component manifest.**  The manifest has four entries:
   `tone_ref_encoder`, `tone_ref_encoder_q8`, `tone_converter`,
   `tone_converter_q8`.  The adapter selects fp32 or q8 at load time based on
   the `quantized` flag.

3. **Griffin-Lim vocoder.**  The mel → waveform step uses a pure-numpy
   Griffin-Lim implementation (no ONNX, no torch).  This avoids a third ONNX
   component (HiFi-GAN) while keeping the runtime dependency-free.  A neural
   vocoder can be added as a future enhancement.

4. **Sample rate 22050 Hz.**  OpenVoice v2 trains and ships at 22050 Hz; all
   input/output audio is resampled to this rate.

Run `python -m conversion.export_openvoice_v2 --output-dir /tmp/ov2-out --no-push`
to generate parity numbers locally.

---

## Worked example: knnvc

`conversion/export_knnvc.py` follows this recipe exactly with two deviations:

1. **Architecture reverse-engineering required.**  The bshall `prematch_g_02500000.pt`
   checkpoint uses a non-standard HiFi-GAN variant with an extra `lin_pre` linear
   projection layer (1024 → 512) before `conv_pre`, and upsample kernel sizes
   (20, 16, 4, 4) rather than the published (16, 16, 4, 4).  The correct architecture
   was determined by inspecting the checkpoint state dict rather than trusting the
   published config JSON.  **Lesson:** always inspect the checkpoint before instantiating
   the model; never assume the published config matches the released weights.

2. **WavLM via `transformers`, not `huggingface_hub.snapshot_download`.**  WavLM-Large
   is loaded via `transformers.WavLMModel.from_pretrained("microsoft/wavlm-large")`
   because `transformers` handles the HF cache correctly and gives a ready-to-use
   `nn.Module`.  Only the HiFi-GAN checkpoint is downloaded via a direct URL.

3. **Two-component manifest.**  The manifest has four entries: `wavlm_encoder`,
   `wavlm_encoder_q8`, `hifigan_vocoder`, `hifigan_vocoder_q8`.  The adapter selects
   fp32 or q8 at load time based on the `quantized` constructor flag.

---

## Worked example: rvc

`conversion/export_rvc.py` exports the two shared base models (ContentVec encoder
and RMVPE F0 predictor).  Per-voice ``net_g`` synthesizers are exported separately
via `conversion/convert_rvc_model.py`.

### Any-to-ONE semantics

RVC is **any-to-ONE**: the target speaker is baked into the voice model at training
time.  The voiceclonnx adapter's ``reference_voice`` parameter accepts the **path to an
RVC ``.onnx`` model** or a Hugging Face repo ID: never a reference audio file.
This is documented in the adapter docstring and README.  Config key: ``default_model``.

### Two-step export

1. **Base models** (shared, one-time):

```bash
python -m conversion.export_rvc --output-dir /tmp/rvc-out --no-push
```

Produces ``contentvec_768l12.onnx`` + ``rmvpe.onnx`` (+ INT8 variants).

2. **Per-voice models** (once per community .pth file):

```bash
python -m conversion.convert_rvc_model myvoice.pth myvoice.onnx \
    --parity-report myvoice_parity.json
```

The helper embeds ``sample_rate`` in the ONNX model metadata so the adapter
can detect 40k vs 48k models automatically.

### Architecture notes

1. **ContentVec via HuBERT architecture.**  ContentVec is a HuBERT-base model
   fine-tuned for content disentanglement.  The export loads it via the
   ``transformers.HubertModel`` class; the community checkpoint
   (``Politrees/RVC_resources / pretrained/hubert_base.pt``) is MIT-licensed.

2. **RMVPE reconstruction.**  RMVPE (yxlllc/RMVPE, MIT) uses a DeepUnet
   architecture.  The export script reconstructs the architecture from scratch
   (same pattern as the kNN-VC HiFi-GAN) and loads the checkpoint from
   ``lj1995/VoiceConversionWebUI / rmvpe.pt``.  If the upstream ``infer_pack``
   package is importable (RVC WebUI checked out), the exact architecture is used
   instead.

3. **net_g (per-voice).**  The export script tries ``infer_pack.models`` first
   (exact upstream architecture); falls back to a minimal self-contained
   reconstruction with the same I/O contract when the WebUI is not installed.
   Partial weight loading is expected for the fallback path.

4. **Three-component pipeline.**  ContentVec and RMVPE are shared across all
   voices; only ``net_g`` is voice-specific.  The adapter lazy-loads the
   correct ``net_g`` per ``reference_voice`` call and caches it.

5. **Sample rate is model-specific.**  RVC v2 models come in 40k and 48k
   variants.  The adapter reads ``sample_rate`` from ONNX model metadata when
   present; otherwise defaults to 40000 Hz.

---

## Weight-license policy: publish with the license stated

voiceclonnx publishes every ONNX export to its public `OpenVoiceOS-Model-Exports/<engine>`
HF repo. The `license` tag of the model card names the upstream weight license, and
the card states its restrictions. `OpenVoiceOS-Model-Exports/cosyvoice` has no card and no `license` tag. Whether a given license (NC, research-only,
Llama-style, …) fits a use case is the downstream user's decision, not a
publishing gate.

The one constraint that DOES bind voiceclonnx itself is code licensing: GPL or
Llama-style upstream **code** is never vendored into this Apache-2.0 repo: those
engines' conversion scripts drive the upstream repo as an external checkout.

---

## Worked example: triaan-vc

TriAAN-VC (ICASSP 2023, MIT license) is a three-component pipeline.
All three components are exported from the GitHub release v1.0 checkpoints.

### License verification

The upstream repository at `winddori2002/TriAAN-VC` carries an MIT license.
The CPC encoder checkpoint (`cpc.pt`) is derived from `facebookresearch/CPC_audio`,
also MIT.  The ParallelWaveGAN vocoder is MIT via `kan-bayashi/ParallelWaveGAN`.
All three weights are distributable.

### Deviations from standard export

**CPC encoder: load via upstream code, not reconstruction**: the TriAAN-VC
repository bundles `facebookresearch/CPC_audio` source under `src/cpc.py`.
Use `load_cpc(ckpt_path)` from that module; it performs a strict state-dict
load into the real `CPCModel` with `ChannelNorm` (per-channel layer-norm with
affine transform) and correct `Conv1d` `padding=3/2/1/1/1` for each layer.

A reconstruction of the architecture from the checkpoint keys passes a parity
check against itself and still gives noise. Always check ONNX parity against
the upstream torch forward, not against a reconstruction.

**TriAAN-VC model key names**: the upstream `model.py` class attribute names
(`cnt_encoder`, `spk_encoder`, `rnn_layer`, `linear`) differ from an initial
reconstruction (`content_enc`, `speaker_enc`, `rnn`, `rnn_proj`).
The model is loaded directly from a local clone of the upstream repo to guarantee
exact architecture match.

**`_AttrDict` parameter objects**: the `TriAANVC` constructor uses encoder/decoder
params as both dict-spread (`ContentEncoder(**encoder_params)`) and attribute
access (`encoder_params.c_out`).  `SimpleNamespace` supports attributes but not
`**`-spread; `easydict.EasyDict` is an optional dep.  A minimal `_AttrDict(dict)`
subclass (pure stdlib) resolves both access patterns.

**TriAAN output denormalization (`mel_stats.npy`)**: the TriAAN-VC model is
trained to output mel spectrograms in a normalized space (zero-mean, unit-variance
per mel bin, using `base_data/mel_stats.npy`).  The upstream `convert.py` denormalizes
the output before writing it to disk: `output = output * std + mean`.  The
ParallelWaveGAN vocoder then re-normalizes with its own VCTK training stats
(`vocoder/vctk_stats.npy`).

The adapter must apply this denormalization between the TriAAN and PWG steps.
Omitting it passes doubly-normalized mel to the vocoder → the signal is in the
wrong range → noise output even though parity tests pass.  `mel_stats.npy` is
bundled in the HF repo (`OpenVoiceOS-Model-Exports/triaan-vc`) and loaded by the adapter.

**dynamo=False**: PyTorch 2.9+ defaults to the new dynamo-based ONNX exporter,
which raises `ValueError: Found conflicts between user-specified ranges and
inferred ranges` on TriAAN-VC's dynamic attention maps.  Pass `dynamo=False`
to force the legacy TorchScript-based export path.

**scipy.signal.kaiser compatibility**: `parallel_wavegan` imports
`from scipy.signal import kaiser`, removed in newer scipy.  Patch before
importing the package:

```python
import scipy.signal
from scipy.signal.windows import kaiser
scipy.signal.kaiser = kaiser
```

**PWG `assert c.size(-1) == z.size(-1)` bypass**: the standard PWG `forward(z, c)`
asserts that the upsampled conditioning length matches the noise length; this assert
cannot be traced by TorchScript.  The wrapper calls `model.upsample_net(mel)` first,
reads the resulting `T_audio`, then passes noise of that exact length and reimplements
the WaveNet forward inline (bypassing the assert).

**Actual upsample factor**: expected `4×4×5×2 = 160×` but actual `ConvInUpsampleNetwork`
with `aux_context_window=2` produces `~147.2×` at T=50 (7 360 audio samples for 50 mel
frames).  The wrapper must read `T_audio = c_up.shape[-1]` dynamically.

**Noise input**: the vocoder is exported with explicit `(mel, noise)` inputs (not
the upstream `model.inference()` which generates noise internally).  This makes the
ONNX graph deterministic and allows the adapter to pass its own noise tensor.

---

## Appendix: FocalCodec export notes

### ISTFT not in ONNX

The Vocos ISTFT head uses `nn.functional.fold` with a dynamic `output_size = int((T-1)*hop+win)`
which converts a tensor to a Python int inside the tracer: incompatible with both the legacy
TorchScript ONNX exporter and the dynamo-based exporter (the latter produces a `DFT` node that
ORT 1.x rejects with a `is_onesided` conflict).

The solution: export only the **Vocos backbone + linear projection** (`focalcodec_vocoder.onnx`)
which maps `(B, T, 1024) → (B, T, n_fft+2)` STFT coefficients, and re-implement the ISTFT in
pure numpy using the known fixed parameters (n_fft=1024, hop=320, win=1024).

The export script compares the numpy ISTFT with the torch decoder.

---

## Appendix: FACodec export notes

FACodec (NaturalSpeech 3, Amphion / Microsoft Research, ICML 2024) disentangles
speech into four subspaces: content, prosody, timbre, acoustic detail.  Voice
conversion swaps the timbre embedding only: no per-speaker training required.

### License verification

The HF repo `amphion/naturalspeech3_facodec` carries `license: apache-2.0` in
its YAML front-matter (verified via HuggingFace Hub API).  The Amphion GitHub
repository (`open-mmlab/Amphion`) is Apache-2.0 at repository level; per-module
headers also carry MIT.  ONNX artifacts are published under Apache-2.0
with provenance stated on the model card.

### Four-component split

The V2 VC path requires four ONNX components:

| File | I/O | Description |
|---|---|---|
| `facodec_encoder.onnx` | wav(1,1,N) → enc_feats(1,256,T) | Convolutional encoder (hop=200) |
| `facodec_timbre.onnx` | enc_feats(1,256,T) → spk_embs(1,256) | 4-layer Transformer → mean-pool |
| `facodec_quantize.onnx` | (enc_feats,mel_20) → vq_ids(6,1,T) | Hierarchical VQ-6 |
| `facodec_decoder.onnx` | (vq_ids,spk_embs) → wav(1,1,N) | vq2emb + AdaIN + conv decoder |

### Prosody mel in numpy

`FACodecEncoderV2.get_prosody_feature(wav)` returns the first 20 mel bins
of a standard log-mel spectrogram (n_fft=1024, hop=200, win=800, n_mels=80,
sr=16000).  This is implemented in pure numpy in the adapter via
`_compute_prosody_mel`: no ONNX component needed.

### Amphion clone

The export script performs a sparse-checkout of `models/codec/ns3_codec` from
the Amphion GitHub repository to load the upstream model classes, then loads
the V2 checkpoint from HF Hub.  The `einops` package is required.

### Export quirks

1. **alias_free_torch UpSample1d/LowPassFilter1d**: both modules call
   `self.filter.expand(C, -1, -1)` where C is read from the runtime input shape.
   The TorchScript exporter cannot export convolutions whose kernel shape depends
   on a dynamic dimension.  Fix: instrument the modules with a capturing wrapper,
   run one dummy forward to record C, then pre-expand the filter as a static buffer
   and replace `forward` with a version using the buffer.

2. **nn.MultiheadAttention dynamic T**: `nn.MultiheadAttention` with
   `batch_first=True` internally reshapes `(B, T, H)` to `(B*n_heads, T, head_dim)`
   using the TorchScript tracer, which bakes T from the dummy input.  Fix: replace
   each `nn.MultiheadAttention` with a `DynamicMHA` that uses
   `F.scaled_dot_product_attention` directly: accepting fully dynamic shapes.
   Both `timbre_encoder` and `melspec_encoder` in the decoder are affected.

3. **Prosody mel T vs encoder T**: the STFT-based mel spectrogram (computed in
   numpy in the adapter) and the convolutional encoder produce slightly different
   frame counts for the same audio length.  The adapter trims or pads `mel_20` to
   match the encoder output T before passing to the quantize component.

### VC recipe

```
vq_post_emb_src = decoder_v2.vq2emb(vq_ids_src, use_residual=False)
wav_out = decoder_v2.inference(vq_post_emb_src, spk_embs_ref)
```

Source prosody and content codes (VQ-1..3) are preserved; the reference
timbre embedding is injected via AdaIN-style conditioning in the decoder.
Residual codes are excluded (`use_residual=False`) to maximise timbre transfer.

## Engine: bicodec (SparkTTS BiCodec)

### Architecture

BiCodec factorizes speech into two complementary token streams:

- **Semantic tokens** (content): Wav2Vec2-XLSR-53 (hidden layers 11, 14, 16
  averaged, 1024-dim) → convolutional encoder → FactorizedVQ → (1, T) int64.
- **Global tokens** (speaker): 128-bin Slaney mel spectrogram → ECAPA-TDNN +
  Perceiver resampler → FSQ → (1, 1, 32) int32 (fixed-length, 32 tokens per
  utterance regardless of duration).

Voice conversion: `source_semantic_tokens + reference_global_tokens → decoder → waveform`.
No auto-regressive LM; single forward pass per chunk.

### aten::stft workaround

`torchaudio.transforms.MelSpectrogram` uses `aten::stft`, which is not
supported in ONNX opset 14.  Rather than bumping to opset 17 (which risks
compatibility issues with other components), the mel spectrogram is computed in
pure numpy at inference time:

- `mel_filterbank.npy` (128×513 float32): librosa Slaney mel filterbank, saved
  at export time.
- `mel_config.json`: STFT parameters (n_fft=1024, win_length=640,
  hop_length=320, fmin=10 Hz, num_mels=128).

The adapter implements reflect-padded STFT + filterbank matrix multiply in
numpy.

### Wav2Vec2 tracing fix

`transformers` (≥4.44) introduced `create_bidirectional_mask` in
`modeling_wav2vec2.py`.  During ONNX tracing, `sdpa_mask` receives a scalar
as `q_length` and crashes with `IndexError: too many indices for tensor`.

Fix: patch at import time before tracing:

```python
import transformers.models.wav2vec2.modeling_wav2vec2 as w2v_mod
w2v_mod.create_bidirectional_mask = lambda *a, **kw: None
```

Apply this in the export script (or bicodec_export_run.py helper) before any
transformers imports.

### Export recipe

```bash
# Install conversion deps
pip install -e ".[convert]"
pip install einx sparktts  # or clone SparkAudio/Spark-TTS and add to PYTHONPATH

# Apply the tracing patch and export
python -u conversion/export_bicodec.py --output-dir /path/to/out
```

Or use the provided helper:

```bash
export PYTHONPATH=/path/to/Spark-TTS:$PYTHONPATH
python -u bicodec_export_run.py
```

The script downloads `SparkAudio/Spark-TTS-0.5B` via HF Hub (LLM weights
skipped with `ignore_patterns=["LLM/*"]`), exports five components, runs
parity checks, quantizes to INT8, writes `config.json`/`provenance.json`, and
optionally pushes to `OpenVoiceOS-Model-Exports/bicodec`.

### License

Upstream weights: **CC BY-NC-SA 4.0** (SparkAudio/Spark-TTS-0.5B).
Upstream code: Apache-2.0.
The `OpenVoiceOS-Model-Exports/bicodec` HF repo states the license plainly on the
model card.  Non-commercial use only.

---

## Appendix: Chatterbox quantization notes

### Source models

The fp32 ONNX artifacts are re-hosted from
[`onnx-community/chatterbox-onnx`](https://huggingface.co/onnx-community/chatterbox-onnx)
(Apache-2.0).  No PyTorch export is needed; this is a pure quantization pass.

### speech_encoder.onnx: Gemm(transB=1) preprocessing bug

`speech_encoder.onnx` (opset 20) contains two `Gemm(transB=1)` nodes in the
S3 RVQ codebook (`s3.quantizer._codebook.project_down`).  When
`onnxruntime.quantization.quantize_dynamic` runs, its internal preprocessor
decomposes every `Gemm` into `MatMul + Add` *before* applying INT8
quantization.  For `Gemm(A, B, bias, transB=1)` the weight B has shape
`(8, 1280)` (output_dim × input_dim).  The preprocessor emits
`MatMul(A, B) + bias` without transposing B, producing a `MatMul((N,1280), (8,1280))`
node whose K-dimensions are incompatible.  ORT's session initializer catches
this via shape inference and raises:

```
[ShapeInferenceError] Incompatible dimensions
```

The `nodes_to_exclude` parameter does not prevent this because the
decomposition runs before the quantization pass, not during it.

**Fix** (`conversion/export_chatterbox.py`): patch the fp32 model before
calling `quantize_dynamic`: transpose the `project_down.weight` initializer
from `(8, 1280)` to `(1280, 8)` and rewrite the two `Gemm` nodes as
`MatMul(A, B_T) + bias`.  The resulting graph is numerically identical to the
original; the shape is now correct for `MatMul((N,1280), (1280,8)) = (N,8)`.

### conditional_decoder.onnx: If-subgraph hang

`conditional_decoder.onnx` (opset 17) has 23,934 nodes and 20 `If` nodes with
subgraph `MatMul` ops.  When `quantize_dynamic` quantizes `MatMul` ops inside
`If` subgraphs, ORT's session initializer hangs indefinitely during graph
optimization (not a crash: no error is raised; the process simply never
returns from `InferenceSession(...)`).

**Fix**: enumerate all node names inside `If` subgraphs and pass them to
`nodes_to_exclude`.  Only main-graph `MatMul` nodes are quantized (4,585 of
them); the 40 subgraph nodes are left at fp32.

### Stitch analysis: can speech_encoder + conditional_decoder merge into one graph?

**Verdict: stitchable in principle, impractical due to opset conflict.**

The VC pipeline calls the encoder *twice*:

```
enc(ref_audio) -> tgt_tokens, x_vector, prompt_feat
enc(src_audio) -> src_tokens
speech_tokens  = concat([tgt_tokens, src_tokens], axis=1)   # <-- this is the only glue
dec(speech_tokens, x_vector, prompt_feat) -> waveform
```

The sole inter-session operation (`np.concatenate`) is a plain ONNX `Concat`
node: no non-ONNX control flow, no dynamic dispatch, no Python-side
computation.  A stitched graph taking `(src_audio, ref_audio)` as dual inputs
is structurally sound.

**Why it does not work in practice:**

1. **Opset conflict.**  `speech_encoder.onnx` uses opset 20 (requires `STFT`
   op available at opset 17+).  `conditional_decoder.onnx` uses opset 17 and
   contains `ReduceL2` with `axes` as an attribute (deprecated in opset 18).
   A merged ONNX graph has one opset version; there is no setting where both
   models are valid simultaneously.

2. **Double weight footprint.**  The VC pipeline needs two independent encoder
   runs (on different audio inputs).  A naive `onnx.compose` merge duplicates
   all encoder initializers, defeating
   any session-startup benefit.  De-duplicating initializers after merging is
   possible but requires custom graph surgery since both copies share the same
   weight names in the original model.

3. **`onnx.compose.merge_models` is two-component only.**  Stitching three
   components (enc_src + enc_ref + dec) requires two separate merge passes or
   manual graph assembly.

The two-model adapter path is the correct design.  Introducing `stitched=True`
as an adapter option would add complexity for zero runtime benefit (ORT already
amortises weight loading across sessions sharing a cache).

**Recommendation:** keep the two-session path.  If a single-file distribution
is needed, pack the two fp32 models into a ZIP/tar alongside the adapter; do
not attempt a merged ONNX graph.

---

## Appendix: CosyVoice export notes

### Non-AR VC path

CosyVoice-300M (`FunAudioLLM/CosyVoice-300M`, Apache-2.0) supports voice
conversion without the autoregressive LLM by using three components:

| Role | Checkpoint | ONNX artifact |
|---|---|---|
| Source content tokenizer | `speech_tokenizer_v1.onnx` (upstream) | upstream |
| Reference speaker encoder | `campplus.onnx` (upstream, CAM++) | upstream |
| Flow encoder (tokens → mu) | `flow.pt` | `flow_encoder.onnx` |
| ODE flow decoder (mu → mel) | `flow.decoder.estimator.fp32.onnx` (upstream) | `flow_decoder.onnx` |
| HiFiGAN F0 + NSF source | `hift.pt` | `hifigan_f0_source.onnx` |
| HiFiGAN backbone | `hift.pt` | `hifigan_backbone.onnx` |
| Speaker affine layer | extracted from `flow.pt` | `spk_proj.npz` |

Upstream artifacts are downloaded from `FunAudioLLM/CosyVoice-300M` via
`hf_hub_download`; exported artifacts are produced by
`conversion/export_cosyvoice.py`.

### STFT/ISTFT limitation at opset 14

`aten::stft` / `aten::istft` are not representable at opset 14.  The HiFiGAN
`decode()` method calls both internally.  Solution: split HiFiGAN into two
separate ONNX subgraphs at the STFT boundary.

- **`hifigan_f0_source.onnx`**: takes mel `(1, 80, T_mel)`, outputs 1-D NSF
  source signal `(1, 1, T_audio)`.  Contains `ConvRNNF0Predictor` +
  `SourceModuleHnNSF` upsampling; no STFT involved.
- **`hifigan_backbone.onnx`**: takes `(mel, source_stft)` where `source_stft`
  is `(1, 18, T_stft)` (9 real + 9 imaginary bins from numpy STFT).  Outputs
  `(magnitude, phase)` in the same STFT domain; no STFT inside the graph.
- Numpy STFT and ISTFT are computed in the adapter (`_stft` / `_istft` in
  `voiceclonnx/engines/cosyvoice.py`) using scipy's `get_window("hann")` with
  `n_fft=16`, `hop_len=4`, center-pad = `n_fft // 2`.

Parameters (`n_fft=16`, `hop_len=4`, Hann window, center-pad) must match
exactly between the export script and the adapter.  The export script checks
the STFT and the ISTFT round trip against torch.

### NSF source noise tolerance

`SineGen` injects Gaussian noise (`std=0.003`) at every forward pass.  When
exported to ONNX, this noise is baked as a constant in the initializer.  At
inference time the ONNX graph uses the baked constant; the torch reference uses
freshly sampled noise.  This noise causes a parity gap between the two.  Export tolerance is set to `0.15`; a value
above `0.5` would indicate a structural error.

### Dimension matching for backbone export

The backbone's `source_downs` upsampling path requires that `T_stft` (the STFT
frame count of the source signal) matches the upsampled activation length
exactly.  When constructing the dummy input for export, compute the actual
source STFT from a real forward pass of `hifigan_f0_source.onnx`:

```python
src_1d = f0_src_wrapper(dummy_mel).squeeze().numpy()   # (T_audio,)
src_real, src_imag = _numpy_stft(src_1d, n_fft=16, hop_len=4)
dummy_stft = torch.from_numpy(
    np.concatenate([src_real, src_imag], axis=0)[np.newaxis].astype(np.float32)
)  # (1, 18, T_stft) : correct T_stft
```

Using a formula-derived `T_stft` may be off by ±1 frame due to STFT padding,
causing a `RuntimeError: tensor size mismatch` inside the source_resblocks.

### Speaker projection

The `spk_embed_affine_layer` (192 → 80) is a `Linear(192, 80)` inside the
flow model.  It maps the CAM++ 192-d embedding into the 80-d conditioning space
expected by the flow decoder.  Weights are extracted at export time and saved as
`spk_proj.npz` (`weight: (80, 192)`, `bias: (80,)`) so the adapter can apply
the projection in pure numpy without loading the full flow model.

### Reproduce the export

```bash
# Clone CosyVoice source (needed for model class definitions)
git clone https://github.com/FunAudioLLM/CosyVoice /tmp/CosyVoice
pip install /tmp/CosyVoice/third_party/AcademiCodec \
            /tmp/CosyVoice/third_party/Matcha-TTS

# Run export (torch + onnx required)
PYTHONPATH=/tmp/CosyVoice python3 conversion/export_cosyvoice.py \
    --out /tmp/vc-cosy-out --push

# Push to HF Hub (requires HF_TOKEN with write access to the OpenVoiceOS-Model-Exports org)
huggingface-cli upload OpenVoiceOS-Model-Exports/cosyvoice /tmp/vc-cosy-out/cosyvoice
```

The `--push` flag skips re-exporting already-present ONNX files (checks by
filename) and calls `huggingface_hub.upload_folder` directly after export.


**INT8 note**: `quantize_dynamic` on `flow_decoder.onnx` produces weight-only
INT8. [QUANTS.md](QUANTS.md) gives its WER.  The transformer
attention architecture in the flow-matching estimator is sensitive to
weight-only quantization without activation calibration.  Activation-calibrated (static) INT8
via ONNX Runtime calibration tools may recover quality but requires a
representative dataset.

---
[← QUANTS](QUANTS.md) · [Home](index.md) · [facodec →](engines/facodec.md)
