"""Pretrained weight registry, download and cache (no torch needed here).

Weights are GitHub release assets listed in ``pretrained.json`` with SHA-256
hashes. They are downloaded once into the cache directory:

* ``$CLEANBLEED_HOME`` if set, else ``~/.cache/cleanbleed``;
* set ``CLEANBLEED_WEIGHTS_DIR`` to a folder that already holds the ``.pt``
  files (offline / cluster use); hashes are still verified.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

_REGISTRY = json.loads((Path(__file__).with_name("pretrained.json")).read_text())


@dataclass(frozen=True)
class PretrainedInfo:
    name: str
    architecture: str
    sample_rate: int
    channels: int | None  # None: any number of tracks (processed one by one)
    stems: tuple | None
    description: str
    training: str
    file: str
    sha256: str
    bytes: int
    domain: str = "music"

    @property
    def url(self) -> str:
        return _REGISTRY["url"].format(release=_REGISTRY["release"], file=self.file)


WEIGHTS_LICENSE = _REGISTRY["weights_license"]


def list_pretrained() -> tuple[PretrainedInfo, ...]:
    """All released checkpoints (weights licence: ``WEIGHTS_LICENSE``, CC BY-NC-SA 4.0)."""
    return tuple(_info(name) for name in _REGISTRY["models"])


def _info(name: str) -> PretrainedInfo:
    try:
        d = _REGISTRY["models"][name]
    except KeyError:
        raise ValueError(f"Unknown pretrained model {name!r}; available: "
                         f"{', '.join(_REGISTRY['models'])}") from None
    return PretrainedInfo(name, d["architecture"], d["sample_rate"], d["channels"],
                          None if d["stems"] is None else tuple(d["stems"]), d["description"],
                          d["training"], d["file"], d["sha256"], d["bytes"], d.get("domain", "music"))


def cache_dir() -> Path:
    return Path(os.environ.get("CLEANBLEED_HOME", Path.home() / ".cache" / "cleanbleed"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, *, force: bool = False, progress: bool = True) -> Path:
    """Return a verified local path to the named checkpoint, downloading if needed."""
    info = _info(name)
    local = os.environ.get("CLEANBLEED_WEIGHTS_DIR")
    if local:
        path = Path(local) / info.file
        if not path.exists():
            raise FileNotFoundError(f"{path} (CLEANBLEED_WEIGHTS_DIR is set)")
        if _sha256(path) != info.sha256:
            raise RuntimeError(f"Checksum mismatch for {path}")
        return path
    path = cache_dir() / info.file
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".download-", suffix=".pt")
    try:
        if progress:
            print(f"Downloading {info.name} ({info.bytes/1e6:.0f} MB) from {info.url}\n"
                  f"Weights licence: {WEIGHTS_LICENSE} (non-commercial; trained on MUSDB18-derived data)",
                  file=sys.stderr)
        with urllib.request.urlopen(info.url) as r, os.fdopen(fd, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        if _sha256(Path(tmp)) != info.sha256:
            raise RuntimeError(f"Checksum mismatch downloading {info.url}")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path
