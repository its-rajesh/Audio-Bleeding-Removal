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

Input scaling follows training: GIRNet was trained on mixtures normalised to a
joint peak of 0.98; LDWT and CAE were trained on unnormalised simulated mixtures
(peaks about 0.2–0.65). Change it with `model.input_peak = 0.5` (or `None`).

## Provenance and verification

| Name | Source run | Check |
|---|---|---|
| `girnet` | `GIRNET/V4/runs/convolutive/girnet_bf16/best.pt` | Same output as the checkpoint; library pipeline reproduces the per-stem SI-SDR of the SPL convolutive test evaluation (rows 15 and 3005 identical to 0.01 dB; row 1510 within 0.25 dB, input peak 0.94 rescaled to 0.98) |
| `girnet-2ch`, `girnet-3ch` | `GIRNET/V4/runs/channel_count/c2`, `c3` | Same output as the checkpoints |
| `ldwt` | `DWT_IR/runs_pr_ablation/L2_F11/20260226_183007/best.keras` | PyTorch port vs. original Keras model: max relative error 2.8e-6 (random input and a MUSDB test excerpt) |
| `cae` | `Baselines/CAE/runs_cae_plain_pt/<stem>/best.pt` | Library output equals the saved original mixture-phase predictions (`Ypred_cae_mixphase.npy`) on 4 test rows × 3 stems |

The LDWT filter bank is reproduced exactly as implemented in the original code:
with TensorFlow "SAME" padding and odd filter lengths, synthesis is offset by one
sample from analysis, so analysis followed by synthesis is not perfectly
reconstructing (the trained bank alone reconstructs a MUSDB excerpt at about 6 dB
SNR); the network is trained end to end through it.

LDWT was trained with targets that lag the mixture by fixed simulated
propagation delays, so its output is in that delayed timebase; GIRNet and CAE
outputs are aligned with the microphones.
