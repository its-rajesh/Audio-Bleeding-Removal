# Adding a pretrained model

Each model can be added independently (one branch / PR per model). The steps
below take a research checkpoint to `pip install cleanbleed`.

## 1. Architecture

Add a `torch.nn.Module` in `src/cleanbleed/nn/<name>.py` with a config dataclass
and `forward(x: (B, C, T)) -> (B, C, T)` (or a dict with `"estimate"`, plus
`"adjacency"` if it predicts a bleed graph). Export it from `nn/__init__.py` and
handle it in `pretrained._build` (and `_OVERLAP` for its window overlap).

Inference may only use the bleeding input. If the research code used anything
else at test time (clean phase, clean reference, oracle gains), replace it with
an input-only equivalent and say so in the model card.

## 2. Export and check

Add a job to `tools/export_pretrained.py` that loads the research checkpoint,
writes `{"meta": ..., "state_dict": ...}` (no optimiser state) and **checks the
export against the original code** (same output, or a stated tolerance for
ports). `meta` must give `architecture`, `config`, `sample_rate`,
`segment_samples`, `channels` (or `None` for any number of tracks processed one
by one), `stems` (mic order or `None`), `peak` (training input scaling or
`None`), `training` (data), `description`, `license`. Metadata is public: no
local paths, run names or venues.

Checkpoint locations go in a local config (see `tools/export_config.example.json`):

    python tools/export_pretrained.py --config my_export_config.json --out release --only <name>

Then score the library output (`cb.from_pretrained("release/<name>.pt")`) on
real test examples and compare with the original evaluation. Report the
result in `docs/models.md` whether it is good or bad.

## 3. Fine-tuning loss

Add the model's training loss to `training._loss` so `finetune` works.

## 4. Registry

- `models._MODELS`: a `ModelInfo` (with `domain`, `stems`, `channels`,
  `sample_rate`), and the name in `PRETRAINED`. If a legacy adapter already
  uses the name, rename the adapter (`<name>-keras`).
- `src/cleanbleed/pretrained.json`: the entry (file, sha256, bytes,
  architecture, sample_rate, channels, stems, description, training, domain),
  copied from `release/manifest.json`.

## 5. Tests and docs

- `tests/test_pretrained.py`: a tiny-config shape and fine-tune test, and a
  released-weight test. Run the suite against the new files before uploading:

      CLEANBLEED_WEIGHTS_DIR=release python -m unittest discover -s tests

- README: rows in "Which model for my recording?" and "Pretrained models"
  (mics, order, rate, domain), and the citation (published papers with DOI;
  papers under review marked "Under review" only).
- `docs/models.md`: architecture row, verification row, and any behaviour users
  should know about.

## 6. Release and publish

1. Bump the version in `pyproject.toml` and `src/cleanbleed/__init__.py`
   (PyPI never accepts a version twice).
2. Set `"release"` in `pretrained.json` to the new tag. All weights download
   from that one tag, so the new release carries **every** `.pt` file, plus
   `release/manifest.json` and `LICENSE-WEIGHTS.md`.
3. Commit, push, tag, and create the GitHub release with the files:

       gh release create vX.Y.Z release/*.pt release/manifest.json LICENSE-WEIGHTS.md --title "cleanbleed X.Y.Z"

   Publishing the release runs `.github/workflows/publish.yml`, which builds
   the package and uploads it to PyPI. To try TestPyPI first, run the workflow
   by hand with target `testpypi`.
4. Check `pip install cleanbleed==X.Y.Z` in a clean environment with an empty
   cache (`CLEANBLEED_HOME=/tmp/empty`), and load the new model.

Releases that change only code (no new weights) keep `"release"` pointing at
the last weights tag and need no files attached.
