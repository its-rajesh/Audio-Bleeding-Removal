# Adding a pretrained model

Each model can be added independently (one branch / PR per model).

1. **Architecture** — add a `torch.nn.Module` in `src/cleanbleed/nn/<name>.py` with
   a config dataclass and `forward(x: (B, C, T)) -> (B, C, T)` (or a dict with
   `"estimate"`, plus `"adjacency"` if it predicts a bleed graph). Export it from
   `nn/__init__.py` and handle it in `pretrained._build`.
2. **Export** — add a job to `tools/export_pretrained.py` that loads the research
   checkpoint, writes `{"meta": ..., "state_dict": ...}` and **checks the export
   against the original model** (same output, or a stated tolerance for ports).
   `meta` must give `architecture`, `config`, `sample_rate`, `segment_samples`,
   `channels`, `stems` (mic order or `None`), `peak` (training input scaling or
   `None`), `training` (data), `description`, `license`.
3. **Loss** — add the model's training loss to `training._loss` so `finetune` works.
4. **Registry** — add a `ModelInfo` in `models._MODELS` (with `domain`, `stems`,
   `channels`, `sample_rate`), the name to `PRETRAINED`, and the manifest entry
   (file, sha256, bytes, domain) to `src/cleanbleed/pretrained.json`.
5. **Release** — upload the `.pt` to a GitHub release. Existing releases are
   immutable: add new files to a new tag and point `pretrained.json` at it
   (per-model URLs may differ).
6. **Tests and docs** — a tiny-config shape/finetune test in `tests/test_pretrained.py`,
   a row in the README tables (domain, mics, order, rate) and in `docs/models.md`
   (provenance and verification), and the citation.
