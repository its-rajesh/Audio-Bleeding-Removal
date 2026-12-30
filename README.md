![CleanBleed: microphone bleed reduction for multitrack music](https://raw.githubusercontent.com/its-rajesh/Audio-Bleeding-Removal/main/docs/assets/cleanbleed-cover.webp)

# CleanBleed

CleanBleed is a Python library for microphone bleed (interference) reduction in
close-microphone multitrack recordings. It ships pretrained **GIRNet**, **LDWT**,
**CAE** and **cGANIR** models that load in one line, applies the training-free **CleanBleed
post-filter** to their output by default, and lets you **fine-tune** any of them on
your own recordings. Each microphone is associated with one intended source;
outputs keep the order, rate, length and scale of the input tracks.

> **Scope.** The pretrained networks are **music** models: they were trained on
> close-microphone multitrack recordings simulated from MUSDB18 pop/rock stems,
> with a **fixed number of microphones** (CAE and cGANIR process each microphone on
> its own) and, for `girnet` and `ldwt`, a **fixed microphone order** (see [Which model for my recording?](#which-model-for-my-recording)).
> They are not speech, orchestral or live-PA models, and performance outside
> their training domain is not guaranteed. Fine-tune them on your own material, or use the training-free methods (KAMIR, post-filter, DSP baselines),
> which make no assumption about instruments.

```mermaid
flowchart LR
    A[Close-mic tracks] --> B[Pretrained model<br/>GIRNet / LDWT / CAE / cGANIR]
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
model = cb.from_pretrained("girnet")          # or "girnet-2ch", "girnet-3ch", "ldwt", "cae", "cganir"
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

## Which model for my recording?

| Your recording | Use | Notes |
|---|---|---|
| 4 close mics: vocals, drums, bass, other (in that order) | `girnet` | music; 44.1 kHz native; predicts a bleed graph |
| 2 or 3 close mics, any instruments of a band | `girnet-2ch` / `girnet-3ch` (auto with `model="girnet"`) | music; order-free |
| 3 close mics: vocals, bass, drums (in that order) | `ldwt` | music; 22.05 kHz native; output lags mics by a few ms |
| One mic (vocals, bass or drums) | `cae` with `stems=["vocals"]` etc. | music; small gains; no post-filter on one track |
| Any number of mics, processed one at a time | `cganir` | music; 22.05 kHz; baseline: reduces bleed but adds artefacts (see model card) |
| Any number of mics, other instruments or ensembles | `kamir` (training-free) or fine-tune a network | KAMIR also returns its estimated leakage matrix |
| Calibrated mixing matrix known | `linear_unmix` | instantaneous mixing only |
| Stationary interference with a bleed-only interval | `spectral_subtraction` | one mic |

Stem order matters for `girnet` (4 mics), `ldwt` and `cae`: give the tracks in
the listed order. Wrong order or wrong count raises an error rather than
silently guessing. `cleanbleed models` prints the same information.

## Pretrained models

| Name | Mics (order) | Rate | Trained on | Size |
|---|---|---|---|---|
| `girnet` | vocals, drums, bass, other | 44.1 kHz | MUSDB18-HQ through simulated rooms (convolutive) | 63 MB |
| `girnet-2ch` | any 2 | 44.1 kHz | all 2-stem subsets of MUSDB18-HQ | 63 MB |
| `girnet-3ch` | any 3 | 44.1 kHz | all 3-stem subsets of MUSDB18-HQ | 63 MB |
| `ldwt` | vocals, bass, drums | 22.05 kHz | MUSDB18 simulated bleed | 126 MB |
| `cae` | one or more of vocals, bass, drums | 22.05 kHz | MUSDB18 simulated bleed, one network per stem | 3 MB |
| `cganir` | any number, each mic separately | 22.05 kHz | MUSDB18 simulated bleed (vocals, bass, drums mics) | 31 MB |

`cb.list_pretrained()` returns the same information. The weights are licensed
CC BY-NC-SA 4.0 (non-commercial; see [License](#license)). The released files were
converted from the research checkpoints and checked against them: GIRNet
reproduces the per-stem SI-SDR of its original convolutive test evaluation, CAE reproduces the
original predictions sample-exactly, and the PyTorch port of LDWT matches the
original Keras model to 3e-6 relative error; the cGANIR generator matches the original
spectrogram pipeline to 1e-6 relative error. Details: [docs/models.md](https://github.com/its-rajesh/Audio-Bleeding-Removal/blob/main/docs/models.md).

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

Its effect depends on the source and bleed level: on GIRNet convolutive test examples it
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
  resolution STFT; LDWT: −SI-SDR + filter-bank regulariser; CAE and cGANIR: magnitude L1).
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
| `cganir-keras`, `cganir_solo` | Multiple / one | Legacy Keras checkpoints (`[cganir]`/`[solo]` extras) |
| `ldwt-keras`, `cae-keras` | Multiple / one | Legacy Keras checkpoints, see [docs/legacy_adapters.md](https://github.com/its-rajesh/Audio-Bleeding-Removal/blob/main/docs/legacy_adapters.md) |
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
See [baseline notes](https://github.com/its-rajesh/Audio-Bleeding-Removal/blob/main/docs/baselines.md) for assumptions and literature.

## Evaluation and bleed matrices

All metrics are in `cleanbleed.metrics` and work on ordered `(channels, samples)`
arrays; `cb.evaluate` reports them per track, before and after (with `mixture=`),
and their improvements.

```python
scores = cb.evaluate(reference=clean_tracks, estimate=result.audio, mixture=mics)
scores["after"]["bss_sdr"], scores["improvement"]["si_sdr"], scores["after"]["sir_b"]
```

| Metric | Needs | Definition |
|---|---|---|
| `si_sdr` | target reference | zero-mean scale-invariant SDR |
| `sdr` | target reference | plain waveform SDR, no filtering |
| `bss_sdr`, `bss_sir`, `bss_sar` | all ordered references | **BSS Eval** (Vincent et al. 2006), 512-tap distortion filters; identical to `mir_eval.separation.bss_eval_sources` without permutation (verified to 1e-4 dB); `bss_eval(..., window=, hop=)` gives the framewise median |
| `sir`, `sar` | all references, or true `contributions` | instantaneous least-squares projection (GIRNet paper convention) |
| `sir_b`, `bleed_matrix` | ≥ 2 ordered references | **SIR(B)**: FIR fit of each output on all references; `B[i, j]` = energy share of source j in output i |

Two models also give a **reference-free** interference matrix in `Result.bleed_A`
(receiver i, source j); `Result.bleed_A_kind` says which:

| Model | `bleed_A_kind` | Meaning |
|---|---|---|
| GIRNet | `girnet_learned_edge` | predicted graph: learned edge strengths in [0, 1], zero diagonal; per 5-s window in `bleed_A_windows`/`bleed_A_times` |
| KAMIR | `kamir_energy_share` | fitted interference model: energy share of source j at mic i (same convention as SIR(B)'s `B`); `bleed_info` holds `estimated_input_sir_db` and `leakage_per_frequency` (C, C, F) |

```python
r = cb.clean(mics, sr, model="kamir", postprocess="none")
r.bleed_A, r.bleed_info["estimated_input_sir_db"]      # no references needed
B = cb.sir_b(clean_tracks, mics).B                      # reference-based counterpart
```

GIRNet's A is a learned quantity, not calibrated energy, so compare its ranking,
not its values, with `B`. KAMIR's A is a model estimate: in a synthetic
three-mic test with true input SIR(B) of 11–13 dB it estimated 1–8 dB, i.e. it
overestimated bleed, partly because of its `min_leakage` floor (0.05 by default).
Use long windows (`chunk_seconds` 30 s by default, or `None`): in short windows
where a source is silent, KAMIR still assigns it energy and the matrix is unreliable.

- No permutation search or automatic alignment is applied. SIR(B) alignment is
  set explicitly with `max_delay` (samples). Undefined metrics are NaN (JSON null).
- For long recordings, SIR(B) and BSS Eval are costly; use `bss_options={"window": ...}`
  or crop, and check SIR(B)'s `explained_percent` and convergence.

```bash
cleanbleed evaluate --reference target.wav --estimate cleaned.wav --mixture mixture.wav -o scores.json
```

## Add a model

To add a new pretrained network to the package (architecture in `src/cleanbleed/nn/`,
export and check in `tools/export_pretrained.py`, registry entry, release asset),
follow [docs/adding_models.md](https://github.com/its-rajesh/Audio-Bleeding-Removal/blob/main/docs/adding_models.md). For your own use without
releasing weights, register a factory:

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

- **Code:** MIT ([LICENSE](https://github.com/its-rajesh/Audio-Bleeding-Removal/blob/main/LICENSE)).
- **Pretrained weights:** CC BY-NC-SA 4.0 ([LICENSE-WEIGHTS.md](https://github.com/its-rajesh/Audio-Bleeding-Removal/blob/main/LICENSE-WEIGHTS.md)). They
  were trained on MUSDB18-derived data, which is licensed for non-commercial research,
  so the weights carry matching non-commercial, share-alike terms. Fine-tuned weights
  derived from them are covered by the same terms. For commercial use, retrain on data
  you are licensed to use; the training code is MIT.

## Citation

Please cite the paper behind each model or metric you use. Papers marked
*under review* have no final reference yet; cite them as below and check back
for the published version.

| Component | Paper | Status | Code |
|---|---|---|---|
| `girnet`, `girnet-2ch`, `girnet-3ch`, GIRNet bleed graph A | R. Rameshbabu, S. Reddy, P. Rajan and R. M. Corey, "GIRNet: Directed-Graph Learning for Interpretable Microphone Bleed Reduction" | under review | [GIRNet](https://github.com/its-rajesh/GIRNet) |
| `ldwt`, SIR(B) / direct bleed analysis | R. Rameshbabu, R. Fernando and R. M. Corey, "End-to-End Learnable Discrete Wavelet Transform Frontends for Multitrack Music Bleed Reduction" | under review | [LearnableDWT_FrontEnds](https://github.com/its-rajesh/LearnableDWT_FrontEnds) |
| `cganir`, `cganir_solo` | R. Rajesh, R. Fernando, P. Rajan and R. M. Corey, "Bleed No More: Generative Interference Reduction for Musical Recordings," *Proc. IEEE ICASSP*, 2026 | published | [cGAN-IR](https://github.com/its-rajesh/cGAN-IR) |
| `cae` (CAE interference reduction) | R. Rajesh and P. Rajan, "Neural Networks for Interference Reduction in Multi-Track Recordings," *Proc. IEEE WASPAA*, New Paltz, NY, 2023, pp. 1–5, [doi:10.1109/WASPAA58266.2023.10248133](https://doi.org/10.1109/WASPAA58266.2023.10248133) | published | [IRMR](https://github.com/its-rajesh/IRMR) |
| `kamir`, KAMIR leakage matrix | T. Prätzlich, R. M. Bittner, A. Liutkus and M. Müller, "Kernel Additive Modeling for Interference Reduction in Multi-Channel Music Recordings," *Proc. IEEE ICASSP*, 2015, pp. 584–588, [doi:10.1109/ICASSP.2015.7178036](https://doi.org/10.1109/ICASSP.2015.7178036) | published | (reimplementation) |
| `bss_eval` (SDR/SIR/SAR) | E. Vincent, R. Gribonval and C. Févotte, "Performance Measurement in Blind Audio Source Separation," *IEEE Trans. Audio, Speech, Lang. Process.*, 14(4):1462–1469, 2006, [doi:10.1109/TSA.2005.858005](https://doi.org/10.1109/TSA.2005.858005) | published | |
| Training data of all pretrained weights | Z. Rafii, A. Liutkus, F.-R. Stöter, S. I. Mimilakis and R. Bittner, "MUSDB18-HQ — an uncompressed version of MUSDB18," 2019, [doi:10.5281/zenodo.3338373](https://doi.org/10.5281/zenodo.3338373) | dataset | |

```bibtex
@misc{rameshbabu_girnet,
  author = {Rameshbabu, Rajesh and Reddy, Santhosh and Rajan, Padmanabhan and Corey, Ryan M.},
  title  = {{GIRNet}: Directed-Graph Learning for Interpretable Microphone Bleed Reduction},
  note   = {Under review}
}
@misc{rameshbabu_ldwt,
  author = {Rameshbabu, Rajesh and Fernando, Rashen and Corey, Ryan M.},
  title  = {End-to-End Learnable Discrete Wavelet Transform Frontends for Multitrack Music Bleed Reduction},
  note   = {Under review}
}
@inproceedings{rajesh2026bleednomore,
  author    = {Rajesh, R. and Fernando, Rashen and Rajan, Padmanabhan and Corey, Ryan M.},
  title     = {Bleed No More: Generative Interference Reduction for Musical Recordings},
  booktitle = {Proc. IEEE Int. Conf. Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2026}
}
@inproceedings{rajesh2023neural,
  author    = {Rajesh, R. and Rajan, Padmanabhan},
  title     = {Neural Networks for Interference Reduction in Multi-Track Recordings},
  booktitle = {Proc. IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (WASPAA)},
  year      = {2023},
  pages     = {1--5},
  doi       = {10.1109/WASPAA58266.2023.10248133}
}
```

The CleanBleed post-filter has no paper yet; cite this repository for it.
