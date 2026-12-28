![CleanBleed — audio bleed removal](docs/assets/cleanbleed-cover.webp)

# CleanBleed

CleanBleed is a Python toolkit for microphone bleed reduction from a single close microphone or synchronized multitrack recordings. Each microphone is associated with one intended source; each output preserves the order of its corresponding input track. Solo models require a suitable target-specific prior or interference profile; removing arbitrary bleed from one microphone is not identifiable in general.

```mermaid
flowchart LR
    A[Microphone recordings] --> B{Available microphones}
    B -->|One| C[CAE / cGANIR solo / spectral subtraction]
    B -->|Multiple| D[KAMIR / GIRNet / LDWT / cGANIR waveform / DSP]
    C --> E[Optional postprocessing]
    D --> E
    E --> F[Cleaned tracks]
    F --> G[Optional reference-based evaluation]
    D --> H[GIRNet predicted bleed A]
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

One mono or multichannel WAV or an explicit ordered list of mono WAVs is accepted.
Python arrays use `(channels, samples)` and require an explicit sample rate. A one-dimensional mono array is accepted and converted to `(1, samples)`; outputs always use the two-dimensional contract.
Tracks must be synchronized, equal length, and at the same rate. Output
preserves ordering, rate, length, and floating-point amplitude; no independent
channel normalization or automatic clipping. Install optional `[audio]`
dependencies for non-WAV inputs. Listening and reference checks are recommended.

See the [API reference](docs/api.md), [file-processing example](examples/basic.py),
and [metric smoke example](examples/metric_smoke.py).

CLI:

```bash
cleanbleed models
cleanbleed models --channels 1
cleanbleed models --channels 4
cleanbleed remove vocals.wav bass.wav drums.wav other.wav --model kamir -o cleaned.wav
cleanbleed remove mixture.wav --model kamir --postprocess residual -o cleaned.wav
```

## Model catalog

| Model ID | Input | Weights / requirements |
|---|---|---|
| `kamir` | Multiple synchronized mics | Built-in; no weights, KAMIR-style spectral backfitting |
| `girnet` | Multiple (canonical 4) | [GIRNet V4](https://github.com/its-rajesh/GIRNet), compatible local PyTorch checkpoint |
| `ldwt` | Multiple (canonical 3) | [Learnable DWT FrontEnds](https://github.com/its-rajesh/LearnableDWT_FrontEnds), compatible local Keras checkpoint |
| `cganir` | Multiple (waveform variant) | [cGAN-IR](https://github.com/its-rajesh/cGAN-IR), compatible local waveform checkpoint |
| `cae` | One target microphone | [Legacy CAE](legacy/CAE), target-specific local Keras checkpoint |
| `cganir_solo` | One target microphone | [Vocal cGANIR](https://github.com/its-rajesh/cGAN-IR), target-specific local Keras checkpoint |
| `spectral_subtraction` | One microphone | Built-in; interference-only time interval |
| `ratio_mask` | Multiple | Built-in; heuristic gain based on cross-track power |
| `linear_unmix` | Multiple | Built-in; supplied instantaneous mixing matrix |
| Custom | Declared by developer | Registry or inference callable |

Use `cb.list_models(channels=x.shape[0])` to discover input-compatible models.
The listed channel counts for neural multitrack models are canonical research configurations;
the actual checkpoint determines the required count and channel order. The base library
does not bundle publicly downloadable trained checkpoints. The five research repositories
were checked: no tracked neural weight files or GitHub release assets were found.
Neural adapters have not been validated against trained weights in this release. No
random-weight fallback is used. Load only trusted checkpoints and research code.

### Solo microphone

```bash
pip install 'cleanbleed[solo] @ git+https://github.com/its-rajesh/Audio-Bleeding-Removal.git'
cleanbleed remove vocal.wav --model cae --checkpoint /path/to/bleed_CAE.h5 -o vocal-clean.wav
cleanbleed remove vocal.wav --model cganir_solo --checkpoint /path/to/vocal_generator.h5 -o vocal-clean.wav
```

Solo CAE uses the archived stacked nine-frame magnitude layout (3F × 3);
overlapping estimates are averaged, rather than using the legacy edge-frame decoder.
Solo cGANIR uses the fixed-size dB spectrogram generator (F × frames).
Both default to 22.05 kHz, FFT 2048, hop 512 and mixture-phase synthesis;
for cGANIR use `phase="griffinlim"` if matching the archived synthesis,
and match `db_ref` and `top_db` to the actual training preprocessing.
The target instrument must match the checkpoint. These are deployment adapters,
not claims of exact original evaluation reproduction.

### Training-free baselines

```python
# A mono recording with interference-only activity from 0 to 1.5 s.
x, sr = cb.load("vocal.wav")
y = cb.debleed(x, sr, model="spectral_subtraction",
               model_options={"noise_interval": [0, 1.5]})

# All mics, with a known instantaneous mixing matrix M from calibration.
y = cb.debleed(mics, sr, model="linear_unmix",
               model_options={"mixing_matrix": M, "regularization": 1e-4})

# All mics, no calibration: heuristic cross-channel mask.
y = cb.debleed(mics, sr, model="ratio_mask",
               model_options={"leakage": 0.1})
```

Spectral subtraction follows the noise-profile principle of [Boll (1979)](https://doi.org/10.1109/TASSP.1979.1163209);
it is suitable for approximately stationary interference, not arbitrary musical bleed.
The ratio mask is a simple Wiener-inspired proxy, not a full multichannel Wiener
filter; it may suppress valid target energy when microphone gains or source levels differ.
Linear unmixing solves a known instantaneous model, not blind or reverberant separation.
See [baseline notes](docs/baselines.md) for assumptions and literature.

### Multitrack models

GIRNet example:

```bash
pip install 'cleanbleed[girnet] @ git+https://github.com/its-rajesh/Audio-Bleeding-Removal.git'
git clone https://github.com/its-rajesh/GIRNet.git
cleanbleed remove mixture.wav --model girnet --repo-path ./GIRNet --checkpoint /path/to/best.pt -o cleaned.wav
```

GIRNet expects the upstream `model_config` and `model` checkpoint keys. Its native 5-s/44.1-kHz windows are processed independently with overlap-add, and outputs are resampled back to the original rate. GIRNet returns its predicted bleed adjacency via `Result.bleed_A` (mean over windows), `Result.bleed_A_windows` (W × C × C), and `Result.bleed_A_times` (W × 2, seconds). A[i,j] is the predicted directed edge from source j to receiver i; diagonal is zero. No ground truth is needed. A is a learned graph, not a measured acoustic transfer function or reference-based B matrix. Use `--graph-output bleed.json` to export it. Device can be set with `--model-options '{"device":"cuda"}'`. 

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

This adapter follows the waveform generator's shape in `cGANIR_modified.py` (three channels, 110240 samples in the archived training script). The native rate defaults to 22.05 kHz, and can be set with `model_options={"native_sr": ...}` to match the actual checkpoint. For the separate single-vocal spectrogram generator use `cganir_solo`.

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

SI-SDR, SDR, SIR, SAR and SIR(B) require references. GIRNet predicted A is a reference-free diagnostic, not an objective performance metric. A single clean target reference permits SI-SDR and SDR; SIR/SAR also require separate true interference contributions, and SIR(B) requires multiple ordered clean references.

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

- **SDR**: scale-dependent waveform SDR, direct error without alignment/filtering (not BSS Eval SDR).
- **SI-SDR**: zero-mean scale-invariant SDR.
- **SIR / SAR**: ordered instantaneous least-squares decomposition, matching the GIRNet projection convention. For convolutive mixtures, pass true receiver-specific `contributions[receiver, source, sample]` if available; otherwise clean tracks are proxy bases. The LDWT paper's earlier two-basis SIR/SAR convention is different.
- **SIR(B)**: ratio of fitted target FIR component energy to the summed off-diagonal component energies, using a CPU matrix-free MIMO ridge fit and optional per-pair delay estimation. Returns the bleed matrix, explained percentage, convergence diagnostics, and fitted delays. It is not necessarily numerically identical to the research TensorFlow solver.
- No permutation search or automatic time alignment is applied to SI-SDR/SIR/SAR. SIR(B) alignment is explicitly controlled by `max_delay` in samples. Undefined silent or ambiguous metrics are NaN (JSON null).

```bash
cleanbleed evaluate --reference target.wav --estimate cleaned.wav --mixture mixture.wav --filter-length 512 -o scores.json
```

For long recordings or large FIR orders, SIR(B) is computationally demanding. Check fit convergence and explained percentage before interpreting it.

## Reference-free GIRNet graph

```python
result = cb.clean(mics, sr, model="girnet",
                  model_options={"checkpoint": "best.pt", "repo_path": "GIRNet"})
A = result.bleed_A
A_by_window = result.bleed_A_windows
```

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
result = cleanbleed.clean(audio, 22050, model="cganir_solo",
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
