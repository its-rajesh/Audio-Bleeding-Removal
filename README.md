![CleanBleed — audio bleed removal](docs/assets/cleanbleed-cover.webp)

# CleanBleed

CleanBleed is a Python library for microphone bleed (interference) reduction in
close-microphone multitrack recordings. It ships pretrained **GIRNet**, **LDWT** and
**CAE** models that load in one line, applies the training-free **CleanBleed
post-filter** to their output by default, and lets you **fine-tune** any of them on
your own recordings. Each microphone is associated with one intended source;
outputs keep the order, rate, length and scale of the input tracks.

```mermaid
flowchart LR
    A[Close-mic tracks] --> B[Pretrained model<br/>GIRNet / LDWT / CAE]
    B --> C[CleanBleed post-filter<br/>default, postprocess='none' to skip]
    C --> D[Cleaned tracks]
    B -.-> E[GIRNet bleed graph A]
    F[Your paired recordings] --> G[finetune] --> B
```

## Install

Python 3.10+.

```bash
pip install "cleanbleed[torch] @ git+https://github.com/its-rajesh/Audio-Bleeding-Removal.git"
```

The base install (NumPy, SciPy) has the post-filter, DSP baselines, KAMIR and
metrics; `[torch]` adds the pretrained networks and fine-tuning; `[audio]` adds
non-WAV file reading. For development: clone and `pip install -e ".[torch]"`.

## Quick start

```python
import cleanbleed as cb

x, sr = cb.load(["vocals.wav", "drums.wav", "bass.wav", "other.wav"])  # ordered mics
y = cb.debleed(x, sr, model="girnet")       # pretrained GIRNet + CleanBleed post-filter
cb.save("cleaned.wav", y, sr)
```

Weights are downloaded on first use (checksum-verified) and cached in
`~/.cache/cleanbleed` (`CLEANBLEED_HOME` to move it; `CLEANBLEED_WEIGHTS_DIR` to
use pre-downloaded files offline). `cleanbleed download` fetches them all.

For repeated use, load the model once:

```python
model = cb.from_pretrained("girnet")          # or "girnet-2ch", "girnet-3ch", "ldwt", "cae"
y = model(x, sr)                              # with post-filter
y_raw = model(x, sr, postprocess="none")      # network output only
result = model.process(x, sr)                 # Result: .audio, .raw_estimate, .bleed_A, ...
model.to("cuda")                              # model.net is the torch.nn.Module
```

`model="girnet"` with two or three tracks selects `girnet-2ch` / `girnet-3ch`
automatically. Arrays are `(channels, samples)` with an explicit sample rate;
one multichannel WAV or an ordered list of mono WAVs is accepted. Audio is
resampled to the network rate internally and returned at the input rate.

CLI:

```bash
cleanbleed models --channels 4
cleanbleed remove vocals.wav drums.wav bass.wav other.wav --model girnet -o cleaned.wav
cleanbleed remove mics.wav --model girnet --postprocess none -o raw.wav
cleanbleed remove vocal_mic.wav --model cae --stems vocals -o vocal-clean.wav
```

## Pretrained models

| Name | Mics (order) | Rate | Trained on | Size |
|---|---|---|---|---|
| `girnet` | vocals, drums, bass, other | 44.1 kHz | MUSDB18-HQ through simulated rooms (convolutive; SPL model) | 63 MB |
| `girnet-2ch` | any 2 | 44.1 kHz | all 2-stem subsets of MUSDB18-HQ | 63 MB |
| `girnet-3ch` | any 3 | 44.1 kHz | all 3-stem subsets of MUSDB18-HQ | 63 MB |
| `ldwt` | vocals, bass, drums | 22.05 kHz | MUSDB18 simulated bleed (Table-2 "PRE" model) | 126 MB |
| `cae` | one or more of vocals, bass, drums | 22.05 kHz | MUSDB18 simulated bleed, one network per stem | 3 MB |

`cb.list_pretrained()` returns the same information. The weights are licensed
CC BY-NC-SA 4.0 (non-commercial; see [License](#license)). The released files were
converted from the research checkpoints and checked against them: GIRNet
reproduces the published per-stem SI-SDR of the SPL test set, CAE reproduces the
original predictions sample-exactly, and the PyTorch port of LDWT matches the
original Keras model to 3e-6 relative error. Details: [docs/models.md](docs/models.md).

CAE is a single-microphone model; choose stems in microphone order:

```python
vocal = cb.from_pretrained("cae", stems=["vocals"])          # one mic, no post-filter
trio  = cb.from_pretrained("cae", stems=["vocals", "bass"])  # two mics + post-filter
```

## CleanBleed post-filter (default)

With two or more tracks, every model's estimate is refined by the CleanBleed
post-filter (`postprocess="auto"`, the default). It is training-free: per
frequency it fits the mixing between the microphones and the model estimates,
reconstructs the sources with a multichannel Wiener filter, and applies a
source-aware residual and spatial interference mask. The raw estimate is kept
in `Result.raw_estimate`.

```python
y = cb.debleed(x, sr, model="girnet", postprocess="none")                  # turn it off
y = cb.debleed(x, sr, model="ldwt",
               postprocess_options={"preset": "maximum"})                  # spatial | extra (default) | maximum
y = cb.postprocess_audio(x, my_estimate, method="cleanbleed", sample_rate=sr)  # any separator's output
```

Its effect depends on the source and bleed level: on GIRNet SPL test examples it
changed per-stem SI-SDR by −4.9 to +4.7 dB (largest gains on vocals; losses on
bass/drums at 0 to −5 dB bleed). Compare with `postprocess="none"` on your
material. It assumes estimates are time-aligned with the microphones; LDWT was
trained on delayed targets, so its estimate lags the microphones by a few
milliseconds. Single-track input is never post-filtered.

## Fine-tuning

Any pretrained model can be fine-tuned on paired recordings (bleeding mics,
clean targets of the same shape and order):

```python
model = cb.from_pretrained("girnet-3ch")
history = model.finetune(mixtures, targets, sr, epochs=10, lr=3e-5)   # lists of (C, T) arrays or files
model.save_pretrained("my-girnet.pt")
y = cb.from_pretrained("my-girnet.pt")(x, sr)
```

- No clean targets? Make pairs from clean multitracks:
  `x, A = cb.simulate_bleed(clean, sr, level_db=(-30, -6), max_delay_ms=3)`;
  for GIRNet pass `bleed_matrices=[A, ...]` to also supervise its bleed graph.
- Paired folders: `mixtures, targets, sr = cb.load_pairs("data/")` reads
  `data/<take>/mixture.wav` and `data/<take>/target.wav`.
- Freeze parts: `freeze=("encoder",)` (GIRNet) or `freeze=("dwt",)` (LDWT); list
  names with `model.net.named_parameters()`.
- Validation: pass `val_mixtures`/`val_targets`, otherwise 10% of the takes (or,
  with fewer than five takes, the last 10% of each) is held out. The best
  validation weights are kept; `save_best="ckpt.pt"` writes them during training.
- Losses follow each model's training recipe (GIRNet: −SI-SDR + L1 + multi-
  resolution STFT; LDWT: −SI-SDR + filter-bank regulariser; CAE: magnitude L1).
- `model.net` is a plain `torch.nn.Module`; use your own training loop if needed.

```bash
cleanbleed finetune data/ --model girnet-3ch --epochs 10 --device cuda -o my-girnet.pt
cleanbleed remove take.wav --model my-girnet.pt -o cleaned.wav
```

## Other models

| Model ID | Input | Requirements |
|---|---|---|
| `kamir` | Multiple synchronized mics | Built-in; KAMIR-style spectral backfitting |
| `spectral_subtraction` | One microphone | Built-in; interference-only time interval |
| `ratio_mask` | Multiple | Built-in; heuristic gain based on cross-track power |
| `linear_unmix` | Multiple | Built-in; supplied instantaneous mixing matrix |
| `cganir`, `cganir_solo` | Multiple / one | Local Keras checkpoint (`[cganir]`/`[solo]` extras) |
| `ldwt-keras`, `cae-keras` | Multiple / one | Legacy Keras checkpoints, see [docs/legacy_adapters.md](docs/legacy_adapters.md) |
| Custom | Declared by developer | `register_model` or a callable |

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

GIRNet also predicts a directed bleed graph: `A[i, j]` is the learned edge from
source j to microphone i (zero diagonal). It needs no references and is a learned
graph, not a measured transfer function.

```python
result = cb.from_pretrained("girnet").process(mics, sr)
A = result.bleed_A                  # mean over 5-s windows
A_by_window = result.bleed_A_windows  # (windows, C, C); times in result.bleed_A_times
```

`cleanbleed remove ... --model girnet --graph-output bleed.json` exports it.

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
pip install -e ".[torch]"
python -m unittest discover -s tests -v
```

Released weights are built from the research runs with
`tools/export_pretrained.py`, which also checks each export against the original
model and writes `release/manifest.json` (hashes for `src/cleanbleed/pretrained.json`).

Repository layout:

```text
src/cleanbleed/  Maintained Python package (nn/: PyTorch architectures)
docs/            API reference, model card, legacy adapters
tools/           Maintainer scripts (building released weights)
examples/        Runnable examples
tests/           Package tests
legacy/          Original research scripts and notebooks (archived)
```

The historical experiments are preserved in [legacy/](legacy/), with their
original relative paths and contents. See [the archived research README](legacy/RESEARCH_README.md)
for previous results and citations. Legacy scripts are not installed as part
of the library.



## License

- **Code:** MIT ([LICENSE](LICENSE)).
- **Pretrained weights:** CC BY-NC-SA 4.0 ([LICENSE-WEIGHTS.md](LICENSE-WEIGHTS.md)). They
  were trained on MUSDB18-derived data, which is licensed for non-commercial research,
  so the weights carry matching non-commercial, share-alike terms. Fine-tuned weights
  derived from them are covered by the same terms. For commercial use, retrain on data
  you are licensed to use; the training code is MIT.

## Citation

If you use the models, please cite the corresponding papers (GIRNet, LDWT); see
[the archived research README](legacy/RESEARCH_README.md).
