# DSP baselines

These are complementary baselines, not interchangeable solutions.

| Method | Assumption | Failure mode |
|---|---|---|
| Spectral subtraction | Noise-only interval estimates stationary interference PSD | Nonstationary bleed and target overlap |
| Ratio mask | Close-mic power dominance, comparable gains | Quiet target, strong unrelated source or gain imbalance |
| Calibrated linear unmixing | Known, stationary, instantaneous mixing matrix | Reverberation, delays, motion, ill-conditioned matrix |
| KAMIR-style backfitting | Synchronized target-associated microphones, frequency-dependent power mixing | Power-model mismatch and target suppression |

## References and related directions

- S. Boll, “Suppression of acoustic noise in speech using spectral subtraction,”
  IEEE TASSP, 1979. [DOI](https://doi.org/10.1109/TASSP.1979.1163209).
  The implementation uses power subtraction with a floor from a user-identified
  interference-only interval; it is not an exact reproduction.
- A. Liutkus et al., “An overview of informed audio source separation.”
  [Paper](https://files01.core.ac.uk/download/pdf/47094357.pdf).
  A generalized Wiener filter requires estimates of source power and spatial
  information. Our ratio mask is only a scalar heuristic; it does not estimate
  source spatial covariance.
- S. Leglaive, R. Badeau, and G. Richard, “Multichannel audio source separation
  with probabilistic reverberation modeling,” WASPAA 2015.
  [Paper](https://perso.telecom-paristech.fr/grichard/Publications/2015-Leglaive-Waspaa.pdf).
  Explains the convolutive model; calibrated linear unmixing is its instantaneous
  limiting case, not a reproduction of their probabilistic method.
- D. Fano Yela et al., “Interference reduction in music recordings combining
  kernel additive modelling and non-negative matrix factorization.”
  [Preprint](https://arxiv.org/abs/1609.06210).
  Semi-supervised NMF and adaptive kernel selection are useful next additions;
  not implemented here.

Validate bleed removal and target preservation separately on known contributions.
Do not infer metric gains from a signal merely becoming quieter.
