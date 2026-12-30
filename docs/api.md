# CleanBleed API

Use synchronized, ordered close-microphone recordings. Each array is
`(channels, samples)`, each channel corresponds to one intended source, and
`sr` is the sampling rate in Hz. Neither file loading nor processing
silently downmixes, independently peak-normalizes, or changes channel order.
The functions accept NumPy arrays, which can be passed to and from other audio
libraries without copying through temporary audio files.

## Functional interface

| Function | Return | Purpose |
|---|---|---|
| `load(paths)` | `(audio, sr)` | Read one mono or multichannel WAV or an ordered list of same-rate mono WAV files. |
| `save(path, audio, sr)` | None | Write floating-point multichannel WAV. |
| `from_pretrained(name_or_path, stems=None, device=None)` | PretrainedModel | Load `girnet`, `girnet-2ch`, `girnet-3ch`, `ldwt`, `cae`, `cganir` or a saved `.pt`. |
| `list_pretrained()` / `download(name)` | infos / path | Released weights and local cache. |
| `finetune(model, mixtures, targets, sr, **options)` | PretrainedModel | Fine-tune (same as `model.finetune`). |
| `simulate_bleed(clean, sr, level_db=..., max_delay_ms=..., matrix=..., rirs=...)` | `(mixture, A)` | Make training pairs from clean multitracks. |
| `load_pairs(root, mixture=..., target=...)` | `(mixtures, targets, sr)` | Read paired take folders. |
| `cleanbleed_postfilter(mixture, estimate, sr, preset=...)` | NumPy array | The CleanBleed post-filter alone (>= 2 tracks). |
| `debleed(audio, sr, model=..., model_options=..., postprocess="auto", postprocess_options=...)` | NumPy array | Remove bleed with the selected model (post-filter on by default). |
| `clean(audio, sample_rate, ...)` | `Result` | Same processing with raw model estimate and metadata. |
| `postprocess_audio(mixture, estimate, method=..., **options)` | NumPy array | Apply only a postprocessor. |
| `list_models(channels=None, input_mode=None)` | Tuple of ModelInfo | List available adapter names, status, input mode and descriptions. |
| `load_model(name, **options)` | Callable | Initialize a backend. |
| `register_model(name, factory, description=...)` | None | Register an external model factory. |
| `evaluate(reference, estimate, mixture=..., contributions=..., bleed_options=...)` | Dictionary | Reference-based per-channel metrics and before/after improvements. |

The legacy public names `load_audio` and `save_audio` remain supported.

## Reusable model

Use `Separator` for batch inference or interactive work. The constructor
initializes the backend once.

```python
import cleanbleed as cb

separator = cb.Separator("kamir", model_options={"iterations": 5})
for filename in ("take1.wav", "take2.wav"):
    x, sr = cb.load(filename)
    y = separator(x, sr)
    cb.save(filename.replace(".wav", "-clean.wav"), y, sr)
```

- `separator(audio, sr)` or `separator.debleed(audio, sr)`: waveform array.
- `separator.process(audio, sr)`: Result object.
- `Result.audio`: processed output; `Result.raw_estimate`: pre-postprocessing
  estimate; `Result.sample_rate`, `Result.model`, `Result.postprocess`:
  processing metadata; `Result.save(path)`: write WAV.

## PretrainedModel

| Member | Purpose |
|---|---|
| `model(audio, sr, postprocess="auto")` / `.debleed` | Cleaned waveform. |
| `.process(audio, sr, ...)` | `Result` with raw estimate and GIRNet graph. |
| `.predict(audio, sr, return_graph=False)` | Network output only. |
| `.finetune(mixtures, targets, sr, epochs, steps_per_epoch, batch_size, lr, segment_seconds, freeze, val_mixtures, val_targets, bleed_matrices, save_best, device, amp)` | Fine-tune in place; returns per-epoch history. |
| `.save_pretrained(path)` | Write weights + metadata. |
| `.to(device)`, `.net`, `.meta`, `.sample_rate`, `.channels`, `.stems`, `.input_peak` | Device, torch module, metadata. |

See the [model card](models.md). cGANIR and the legacy Keras adapters require
compatible local checkpoints ([legacy adapters](legacy_adapters.md)); no model
silently uses random weights.

## Evaluation module

Use `cleanbleed.metrics` for independent metrics:

```python
from cleanbleed.metrics import si_sdr, sdr, sir, sar, sir_sar, sir_b, bss_eval, evaluate
```

`bss_eval(reference, estimate, filter_length=512, window=None, hop=None)` returns
BSS Eval SDR/SIR/SAR per track (mir_eval definitions, no permutation).
`Result.bleed_A_kind` labels reference-free matrices: `girnet_learned_edge` or
`kamir_energy_share` (see the README "Evaluation and bleed matrices").

All require synchronized references. For mono with only the target reference, evaluate returns SI-SDR and SDR; with receiver-specific target and interference contributions it also returns SIR/SAR. SIR(B) requires multiple ordered reference tracks.

GIRNet provides reference-free `Result.bleed_A` (unweighted window mean), `Result.bleed_A_windows` and `Result.bleed_A_times` (start/end seconds). These are the raw model predictions before postprocessing and are distinct from SIR(B). SIR/SAR are ordered projection metrics;
receiver-specific contributions are preferable for reverberant mixtures.
SIR(B) estimates an effective FIR bleed matrix; inspect its convergence and
explained-energy diagnostics. Its filter length and delay limits are samples.
See the [evaluation notes](../README.md#evaluation) for assumptions.

## Compatibility and development

CleanBleed is still pre-1.0. The simple API is intended as the maintained
interface; exact backend configuration and metrics should accompany published
experimental results. Run the repository tests before releasing a model adapter.

Examples: [file processing](../examples/basic.py) and
[synthetic metric smoke test](../examples/metric_smoke.py).
