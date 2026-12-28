# CleanBleed

CleanBleed is a Python toolkit for microphone bleed reduction in synchronized multitrack recordings. Each microphone is associated with one intended source; each output preserves the order of its corresponding input track. This is not general single-mixture stem separation.

```mermaid
flowchart LR
    A[Ordered microphone recordings] --> B[Select bleed-reduction model]
    B --> C[Estimated target tracks]
    C --> D[Optional postprocessing]
    D --> E[Cleaned multitrack WAV]
    E --> F[Optional reference-based evaluation]
```

## Install

Python 3.10+.

```bash
pip install git+https://github.com/its-rajesh/Audio-Bleeding-Removal.git
```

For development: clone this repository and run `pip install -e .`. The package is not yet published on PyPI. The base install uses NumPy and SciPy; optional neural backends are installed separately.

## Quick start

```python
import cleanbleed as cb

x, sr = cb.load(["vocals.wav", "bass.wav", "drums.wav", "other.wav"])
y = cb.debleed(x, sr, model="kamir")
cb.save("cleaned.wav", y, sr)
```

For repeated inference, initialize a model once:

```python
separator = cb.Separator("kamir")
y = separator(x, sr)
```

For raw estimates and processing metadata, use the richer interface:

```python
result = separator.process(x, sr)
result.save("cleaned.wav")
```

One multichannel WAV or an explicit ordered list of mono WAVs is accepted.
Python arrays use `(channels, samples)` and require an explicit sample rate.
Tracks must be synchronized, equal length, and at the same rate. Output
preserves ordering, rate, length, and floating-point amplitude; no independent
channel normalization or automatic clipping. Install optional `[audio]`
dependencies for non-WAV inputs. Listening and reference checks are recommended.

See the [API reference](docs/api.md), [file-processing example](examples/basic.py),
and [metric smoke example](examples/metric_smoke.py).

CLI:

```bash
cleanbleed models
cleanbleed remove vocals.wav bass.wav drums.wav other.wav --model kamir -o cleaned.wav
cleanbleed remove mixture.wav --model kamir --postprocess residual -o cleaned.wav
```

## Model catalog

| Model | Status | Notes |
|---|---|---|
| KAMIR | Built-in, no weights | Refactored training-free spectral backfitting baseline from the original repository. Dynamic channel count; numerical fixes and optional overlapping chunks. Not a bitwise replica of the paper implementation. |
| GIRNet | Local checkpoint adapter | [GIRNet V4](https://github.com/its-rajesh/GIRNet); expects the upstream PyTorch code, compatible checkpoint, and checkpoint-specific channel order (canonical: four, 44.1 kHz). |
| LDWT | Local checkpoint adapter | [Learnable DWT FrontEnds](https://github.com/its-rajesh/LearnableDWT_FrontEnds); expects the upstream Keras code and compatible base model (canonical: three, 22.05 kHz). |
| cGANIR | Local checkpoint adapter | [cGAN-IR](https://github.com/its-rajesh/cGAN-IR); multichannel waveform Keras generator with (B,C,T,1) input/output. |
| Other models | Registry | Register a factory or supply a callable with the same ordered waveform contract. |

The repository does not bundle research checkpoints. Neural adapters are implemented against the upstream interfaces but have not been validated with trained weights in this release. The package does not substitute another model or generate random weights if an artifact is missing. Only load code and checkpoints you trust.

GIRNet example:

```bash
pip install 'cleanbleed[girnet] @ git+https://github.com/its-rajesh/Audio-Bleeding-Removal.git'
git clone https://github.com/its-rajesh/GIRNet.git
cleanbleed remove mixture.wav --model girnet --repo-path ./GIRNet --checkpoint /path/to/best.pt -o cleaned.wav
```

GIRNet expects the upstream `model_config` and `model` checkpoint keys. Its native 5-s/44.1-kHz windows are processed independently with overlap-add, and outputs are resampled back to the original rate. Device can be set with `--model-options '{"device":"cuda"}'`. 

LDWT:

```bash
pip install 'cleanbleed[ldwt] @ git+https://github.com/its-rajesh/Audio-Bleeding-Removal.git'
git clone https://github.com/its-rajesh/LearnableDWT_FrontEnds.git
cleanbleed remove three_mics.wav --model ldwt --repo-path ./LearnableDWT_FrontEnds --checkpoint /path/to/base.keras -o cleaned.wav
```

LDWT uses the upstream custom layers and reconnects the analysis/synthesis pairs. If a training-wrapper checkpoint cannot be loaded directly, either restore/export a compatible base model using the upstream evaluation script first, or supply the exact nested `model_options` dictionary (filter_length, pr_shifts, pr_lambda, pr_dc_lambda, pr_nyq_lambda, unet_depth, base_filters) so the package can rebuild and load its H5 weights. Never guess architecture options. Match `levels`, `segment_samples`, `native_sr`, and `channels` to the checkpoint via `model_options`. Chunked inference is a deployment choice, not the original evaluation protocol.

cGANIR waveform generator:

```bash
pip install 'cleanbleed[cganir] @ git+https://github.com/its-rajesh/Audio-Bleeding-Removal.git'
cleanbleed remove three_mics.wav --model cganir --checkpoint /path/to/generator_model_final.h5 -o cleaned.wav
```

This adapter follows the waveform generator's shape in `cGANIR_modified.py` (three channels, 110240 samples in the archived training script). The native rate defaults to 22.05 kHz, and can be set with `model_options={"native_sr": ...}` to match the actual checkpoint. It does not support the separate single-vocal spectrogram generators; use a custom predictor for those or other variants.

For KAMIR, override `n_fft`, `hop`, `iterations`, `min_leakage`, or `chunk_seconds` (default 30; `None` for whole recording) in `model_options`.

## Postprocessing

Postprocessing is optional and off by default. `residual` is an experimental conservative spectral attenuation based on the difference between mixture and model estimate. It may remove target material as well as bleed; it is not a verified reproduction of earlier experimental CleanBleed variants.

```python
result = cleanbleed.clean(
    audio, 44100, model="kamir",
    postprocess="residual",
    postprocess_options={"strength": 0.5, "floor": 0.15},
)
# result.raw_estimate retains the unprocessed model output.
# Existing model predictions can also be postprocessed independently:
cleaned = cleanbleed.postprocess_audio(audio, result.raw_estimate, method="residual")
```

## Evaluation

All metrics require synchronized ground-truth references. Do not report them as objective metrics on unlabeled real recordings.

```python
scores = cleanbleed.evaluate(
    reference=clean_tracks,
    estimate=result.audio,
    mixture=audio,
    bleed_options={"filter_length": 512, "max_delay": 0, "regularization": 1e-3},
)
print(scores["after"]["si_sdr"])
print(scores["after"]["sir_b"])
print(scores["improvement"]["si_sdr"])
```

- **SI-SDR**: zero-mean scale-invariant SDR.
- **SIR / SAR**: ordered instantaneous least-squares decomposition, matching the GIRNet projection convention. For convolutive mixtures, pass true receiver-specific `contributions[receiver, source, sample]` if available; otherwise clean tracks are proxy bases. The LDWT paper's earlier two-basis SIR/SAR convention is different.
- **SIR(B)**: ratio of fitted target FIR component energy to the summed off-diagonal component energies, using a CPU matrix-free MIMO ridge fit and optional per-pair delay estimation. Returns the bleed matrix, explained percentage, convergence diagnostics, and fitted delays. It is not necessarily numerically identical to the research TensorFlow solver.
- No permutation search or automatic time alignment is applied to SI-SDR/SIR/SAR. SIR(B) alignment is explicitly controlled by `max_delay` in samples. Undefined silent or ambiguous metrics are NaN (JSON null).

```bash
cleanbleed evaluate --reference target.wav --estimate cleaned.wav --mixture mixture.wav --filter-length 512 -o scores.json
```

For long recordings or large FIR orders, SIR(B) is computationally demanding. Check fit convergence and explained percentage before interpreting it.

## Add a model

A new model should return a finite waveform array of the same shape and order as the input, with no implicit sample-rate or channel-order changes.

```python
def load_my_model(checkpoint):
    # Load the actual trained model and return its inference callable.
    return my_model_inference  # callable (audio, sample_rate) -> audio

cleanbleed.register_model("my-model", load_my_model, "My trained separator")
result = cleanbleed.clean(audio, 44100, model="my-model",
                         model_options={"checkpoint": "trained.pt"})
```

For a cGANIR variant with different preprocessing, pass a configured original inference callable:

```python
result = cleanbleed.clean(audio, 22050, model="cganir",
                         model_options={"predictor": original_cganir_inference})
```

The CLI can use an explicitly trusted local module with `--predictor my_adapter:predict`. The callable must handle the actual model's preprocessing, checkpoint loading, chunking, and inverse transform.

## Development and research

```bash
pip install -e .
python -m unittest discover -s tests -v
```

Repository layout:

```text
src/cleanbleed/  Maintained Python package
docs/            API reference
examples/        Runnable examples
tests/           Package tests
legacy/          Original research scripts and notebooks (archived)
```

The historical experiments are preserved in [legacy/](legacy/), with their
original relative paths and contents. See [the archived research README](legacy/RESEARCH_README.md)
for previous results and citations. Legacy scripts are not installed as part
of the library.

Next release: validate trained checkpoints for each model, add versioned manifests with sample rate/channel order/preprocessing and hashes, publish authorized weights, validate against held-out mixtures and the original metrics, and then release on PyPI.

## License

MIT; upstream research code, data, and checkpoints retain their own terms.
