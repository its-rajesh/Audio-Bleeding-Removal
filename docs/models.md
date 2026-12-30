# Pretrained models

All models take `(channels, samples)` audio, resample to their native rate, run
in overlapping windows, and return audio at the input rate, length and scale.
Files are PyTorch state dicts with a `meta` block (architecture configuration,
rate, microphone order, input normalisation, provenance), loadable with
`torch.load(..., weights_only=True)`.

| Name | Architecture | Params | Mics | Rate | Window | Input scaling |
|---|---|---|---|---|---|---|
| `girnet` | GIRNet V4, graph exchange | 15.7 M | vocals, drums, bass, other | 44.1 kHz | 5 s, 25% overlap | joint peak 0.98 |
| `girnet-2ch` | GIRNet V4 | 15.7 M | any 2 | 44.1 kHz | 5 s | joint peak 0.98 |
| `girnet-3ch` | GIRNet V4 | 15.7 M | any 3 | 44.1 kHz | 5 s | joint peak 0.98 |
| `ldwt` | learnable PR-DWT (2 levels, 11 taps) + 1-D U-Net | 31 M | vocals, bass, drums | 22.05 kHz | 32768 samples, 50% overlap | none |
| `cae` | plain conv. autoencoder magnitude mask, per stem | 3 × 0.27 M | vocals / bass / drums | 22.05 kHz | whole input up to ~12 s | none |
| `cganir` | cGAN generator: 2-D U-Net on the magnitude STFT, dilated bottleneck | 7.7 M | any number, each mic separately | 22.05 kHz | 10 s, 25% overlap | none |

Input scaling follows training: GIRNet was trained on mixtures normalised to a
joint peak of 0.98; LDWT, CAE and cGANIR were trained on unnormalised simulated mixtures
(peaks about 0.2–0.65). Change it with `model.input_peak = 0.5` (or `None`).

## Verification

Each released file was converted from the original training checkpoint and
checked against it (`tools/export_pretrained.py`):

| Name | Check |
|---|---|
| `girnet` | Same output as the training checkpoint; the library pipeline reproduces the per-stem SI-SDR of the original convolutive test evaluation (two examples identical to 0.01 dB; one within 0.25 dB, where an input peak of 0.94 is rescaled to the training peak 0.98) |
| `girnet-2ch`, `girnet-3ch` | Same output as the training checkpoints |
| `ldwt` | PyTorch port vs. original Keras model: max relative error 2.8e-6 (random input and a MUSDB test excerpt) |
| `cae` | Library output equals the original mixture-phase predictions on 4 test excerpts × 3 stems |
| `cganir` | Packaged STFT + generator vs. the original librosa pipeline: max relative error 1.3e-6 on magnitudes (random input and MUSDB test excerpts); on 24 test examples the library output scores 7.0 dB SI-SDR against 7.1 dB in the original evaluation of the full test set |

The LDWT filter bank is reproduced exactly as implemented in the original code:
with TensorFlow "SAME" padding and odd filter lengths, synthesis is offset by one
sample from analysis, so analysis followed by synthesis is not perfectly
reconstructing (the trained bank alone reconstructs a MUSDB excerpt at about 6 dB
SNR); the network is trained end to end through it.

LDWT was trained with targets that lag the mixture by fixed simulated
propagation delays, so its output is in that delayed timebase; GIRNet and CAE
outputs are aligned with the microphones.

cGANIR predicts magnitudes only. The released model rebuilds each waveform with
the phase of the bleeding microphone signal (n_fft 2047, hop 511). On the
simulated MUSDB18 test set (input SI-SDR 14.1 dB, light bleed) it raises SIR by
about 5 dB but lowers SI-SDR to about 7 dB because of the artefacts it adds,
mostly on bass and drums. It is released as a baseline for comparison.
