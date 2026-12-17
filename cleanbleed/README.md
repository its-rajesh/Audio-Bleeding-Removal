# CleanBleed

Training-free offline post-processing for multitrack microphone bleed reduction.
CleanBleed accepts synchronized close-microphone mixtures and initial source
estimates from any separator (e.g., GIRNet), or compatible time-frequency masks.
It estimates a mixing model from the recordings and initial estimates, then
reconstructs the sources with multichannel Wiener filtering and an additional
source-aware residual and spatial mask.

**Scope:** one target source per close microphone, with the same number and order
of microphone tracks and estimates, and at least two tracks. Not a general
single-mixture source separator. A stereo song plus four separated stems does
not meet this input contract. No model weights or clean references are required.

## Install

From the Audio-Bleeding-Removal repository:

```bash
git clone https://github.com/its-rajesh/Audio-Bleeding-Removal.git
cd Audio-Bleeding-Removal/cleanbleed
python -m pip install .
```

Python 3.10+; NumPy and SciPy. The CLI is installed as `cleanbleed`.
For interactive setup, run `cleanbleed` without arguments in a terminal.

## Quick start

### A. Matching mono recordings and estimates

```text
example/
    vocals_input.wav
    drums_input.wav
    bass_input.wav
    vocals_estimate.wav
    drums_estimate.wav
    bass_estimate.wav
```

```bash
cleanbleed --mixture example/ --estimates example/ --output cleaned/
```

The tool matches stems by basename, strips the filename suffixes, and writes
`vocals_postprocessed.wav`, `drums_postprocessed.wav`, etc. in `cleaned/`.
Use `--estimate-suffix _girnet` for the original GIRNet filename convention.
Use `--mixture-suffix '' --estimate-suffix ''` for identically named files in
separate folders. Directory mode processes a **single session** per invocation
and matches files in the immediate directory only.

### B. Multichannel WAVs

```bash
cleanbleed --mixture microphones.wav --estimates predictions.wav --output cleaned/
```

WAVs must have identical sample rates, lengths, and channel order; output
`cleaned/cleaned.wav` retains channel order and length. Use float or integer PCM
WAV files. Input files are never modified; existing output files are not overwritten.

### C. Masks from another model

```bash
cleanbleed --mixture microphones.wav --masks estimates.npy \
  --mask-n-fft 1024 --mask-hop 256 --output cleaned/
```

Provide a NumPy `.npy` file or a `.npz` containing an array named `masks`. Shape:
`(K, F, T)`, one real nonnegative magnitude gain (or complex mask) for each
corresponding microphone, with `F = n_fft//2 + 1`. Directory mode sorts matched
stem names alphabetically; mask channels must follow that order.
The mask grid must match SciPy's periodic Hann STFT, hop, one-sided spectrum,
zero boundary extension, and padded final frame. Real masks are applied to the
corresponding mixture STFT, preserving its phase; complex masks can change phase.

If your model uses a different STFT convention (e.g. PyTorch reflection padding,
different windows, or source images from a separate microphone), reconstruct the
waveform estimates with that model's own synthesis and use mode A or B instead.
Mask FFT size and processing FFT size are independent.

## Suppression settings

| Preset | alpha (residual) | beta (spatial) | Intended use |
|---|---:|---:|---|
| spatial | 2 | 2 | Moderate suppression |
| extra (default) | 5 | 4 | Stronger suppression, pilot-selected |
| maximum | 10 | 6 | More aggressive; can distort targets |

```bash
cleanbleed --mixture example/ --estimates example/ --output stronger/ \
  --preset maximum
cleanbleed --mixture example/ --estimates example/ --output custom/ \
  --alpha 3 --beta 2 --min-gain 0.05 --n-fft 8192
```

`--alpha` and `--beta` override preset values; `--min-gain` is the final mask
floor (default 0.05). The processing window defaults to 8192 samples with 75%
overlap. All are offline parameters, not milliseconds. Long recordings use
10-second independent processing blocks with 1-second overlap and crossfades
by default. Change `--block-seconds` and `--overlap-seconds` as needed.
Settings selected on short excerpts may not generalize; changing sample rate
also changes the physical durations of the STFT windows.

### Optional target-specific refinement

If particular initial estimates retain audible bleed and the source-aware
post-filter barely changes them, try extra cross-instrument cancellation:

```bash
cleanbleed --mixture example/ --estimates example/ --output vocal_refined/ \
  --refine-target vocals --refine-mode hybrid
```

For multichannel WAVs use a zero-based channel index instead of a track name.
This stage is experimental and **off by default**. It estimates interfering
components from the other already-processed tracks using weighted cross-fitted
regression. It can remove desired content, particularly when sources are
correlated or other estimates contain target bleed. Use listening comparisons
and do not apply it to all sources automatically. Other modes: mask, cancel,
aggressive. Blocks shorter than 4096 samples or 0.7 seconds skip this optional
stage because they provide too little regression context.

## Python API

```python
import numpy as np
from cleanbleed import clean, estimates_from_masks

# Floating-point arrays with shape (channels, samples), aligned and ordered.
cleaned = clean(mixture, estimates, sample_rate=44100, preset="extra")

# Or supply model masks on the matching SciPy STFT grid.
cleaned = clean(mixture, masks=masks, sample_rate=44100,
                mask_n_fft=1024, mask_hop_length=256, preset="extra")

# Optional targeted refinement on channel 0 only.
cleaned = clean(mixture, estimates, sample_rate=44100,
                preset="extra", refine_targets=(0,), refine_mode="hybrid")
```

Inputs are floating-point waveforms; scale integer PCM to floating point first
when using the array API directly. Output shape and sample rate are preserved.
CLI outputs are float32 WAV, with no peak normalization or clipping. Values
outside [-1, 1] can occur; some players clip them. Compare at matched playback
levels. No alignment, resampling, or automatic channel permutation is performed.

## Method

For each STFT frequency, estimate H using regularized least squares from X ≈ H Y,
where X is the multichannel mixture and Y contains the initial estimates.
Estimate residual covariance R_e from X - H Y. Let V be a diagonal matrix of
time-varying source powers estimated from Y. The Wiener reconstruction is

```text
Z = V Hᴴ (H V Hᴴ + R_e + ε I)⁻¹ X.
```

A local residual ratio Q estimates evidence of bleed from the difference between
the mixture and scale-aligned initial prediction. A spatial ratio L estimates
the power of the other sources arriving at a target microphone, divided by the
estimated target image power. The mask applied to Z is

```text
M = max(min_gain, 1 / sqrt(1 + alpha Q + beta L)).
```

This is an approximate narrowband mixing model; source contributions are assumed
incoherent for the spatial power sum. Residuals may contain desired components.
Poor or permuted estimates, incorrect alignment, gain mismatch, movement or
strong source correlations may degrade results. This is an offline prototype,
not a guaranteed improvement and not a real-time algorithm.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic signals; no private or licensed recordings are included.
The default extra preset and optional hybrid stage were selected in a small
exploratory listening pilot, not validated on an independent test set.

License: MIT (see the parent repository's LICENSE).
