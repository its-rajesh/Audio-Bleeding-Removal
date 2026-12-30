# Legacy Keras adapters

These adapters load the original Keras checkpoints. The PyTorch `ldwt`, `cae` and `cganir` pretrained models replace them for normal use.

## Solo microphone (`cae-keras`, `cganir_solo`)

```bash
pip install 'cleanbleed[solo] @ git+https://github.com/its-rajesh/Audio-Bleeding-Removal.git'
cleanbleed remove vocal.wav --model cae-keras --checkpoint /path/to/bleed_CAE.h5 -o vocal-clean.wav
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

## Multitrack (`ldwt-keras`, `cganir-keras`)

LDWT:

```bash
pip install 'cleanbleed[ldwt-keras] @ git+https://github.com/its-rajesh/Audio-Bleeding-Removal.git'
git clone https://github.com/its-rajesh/LearnableDWT_FrontEnds.git
cleanbleed remove three_mics.wav --model ldwt-keras --repo-path ./LearnableDWT_FrontEnds --checkpoint /path/to/base.keras -o cleaned.wav
```

LDWT uses the upstream custom layers and reconnects the analysis/synthesis pairs. If a training-wrapper checkpoint cannot be loaded directly, either restore/export a compatible base model using the upstream evaluation script first, or supply the exact nested `model_options` dictionary (filter_length, pr_shifts, pr_lambda, pr_dc_lambda, pr_nyq_lambda, unet_depth, base_filters) so the package can rebuild and load its H5 weights. Never guess architecture options. Match `levels`, `segment_samples`, `native_sr`, and `channels` to the checkpoint via `model_options`. Chunked inference is a deployment choice, not the original evaluation protocol.

cGANIR waveform generator:

```bash
pip install 'cleanbleed[cganir] @ git+https://github.com/its-rajesh/Audio-Bleeding-Removal.git'
cleanbleed remove three_mics.wav --model cganir-keras --checkpoint /path/to/generator_model_final.h5 -o cleaned.wav
```

This adapter follows the waveform generator's shape in `cGANIR_modified.py` (three channels, 110240 samples in the archived training script). The native rate defaults to 22.05 kHz, and can be set with `model_options={"native_sr": ...}` to match the actual checkpoint. For the separate single-vocal spectrogram generator use `cganir_solo`.

For KAMIR, override `n_fft`, `hop`, `iterations`, `min_leakage`, or `chunk_seconds` (default 30; `None` for whole recording) in `model_options`.

