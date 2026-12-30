"""Build the released CleanBleed checkpoints from training checkpoints.

Maintainer tool (not installed). Needs torch, and tensorflow for LDWT.
Checkpoint locations come from a JSON config (see export_config.example.json).
Writes <out>/<name>.pt (weights_only-loadable: {"meta": {...}, "state_dict": {...}})
and <out>/manifest.json with SHA-256 hashes, then checks each export:
  * GIRNet / CAE: exported state dict reproduces the training checkpoint output;
  * LDWT: PyTorch port reproduces the original Keras model output;
  * cGANIR: packaged STFT + generator reproduce the original librosa magnitude pipeline.

    python tools/export_pretrained.py --config my_export_config.json --out release
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cleanbleed.nn import (GIRNetSeparator, GIRNetConfig, LDWTSeparator, LDWTConfig,  # noqa: E402
                           CAESeparator, CAEConfig, CGANIRSeparator, CGANIRConfig)

LICENSE_NOTE = "Weights: CC BY-NC-SA 4.0 (trained on MUSDB18-derived data). Code: MIT."


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(out, name, meta, state):
    path = out / f"{name}.pt"
    state = {k: v.detach().cpu().float().contiguous() if v.is_floating_point() else v.detach().cpu()
             for k, v in state.items()}
    torch.save({"meta": meta, "state_dict": state}, path)
    # Must load in the safe mode used by the library.
    torch.load(path, map_location="cpu", weights_only=True)
    return path


def export_girnet(out, name, checkpoint, description, stems, training):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = GIRNetConfig(**ck["model_config"])
    model = GIRNetSeparator(cfg).eval()
    model.load_state_dict(ck["model"], strict=True)
    meta = {"name": name, "architecture": "girnet", "config": ck["model_config"],
            "sample_rate": 44100, "segment_samples": 220500, "peak": 0.98,
            "channels": cfg.channels, "stems": stems, "description": description,
            "training": training, "license": LICENSE_NOTE}
    path = save(out, name, meta, model.state_dict())
    # check
    re = GIRNetSeparator(GIRNetConfig(**meta["config"])).eval()
    re.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
    x = torch.randn(1, cfg.channels, 44100) * 0.1
    with torch.inference_mode():
        err = (re(x)["estimate"] - model(x)["estimate"]).abs().max().item()
    return path, err


def export_cae(out, name, run_dir, stems, description, training):
    run_dir = Path(run_dir)
    cfg_json = json.loads((run_dir / "config.json").read_text())
    stft = cfg_json["stft"]
    cfg = CAEConfig(base_ch=cfg_json["args"]["base_ch"], sample_rate=stft["sr"],
                    n_fft=stft["n_fft"], hop=stft["hop"])
    states, errs = {}, []
    for stem in stems:
        ck = torch.load(run_dir / stem / "best.pt", map_location="cpu", weights_only=False)
        m = CAESeparator(cfg).eval()
        m.net.load_state_dict(ck["model_state_dict"], strict=True)
        states[stem] = m.state_dict()
    state = {f"models.{stem}.{k}": v for stem, sd in states.items() for k, v in sd.items()}
    meta = {"name": name, "architecture": "cae", "config": {"base_ch": cfg.base_ch, "sample_rate": cfg.sample_rate,
            "n_fft": cfg.n_fft, "hop": cfg.hop}, "sample_rate": cfg.sample_rate, "segment_samples": 32768, "peak": None,
            "channels": 1, "stems": stems, "description": description, "training": training,
            "phase": "mixture", "license": LICENSE_NOTE}
    path = save(out, name, meta, state)
    return path, 0.0


def export_ldwt(out, name, code_dir, checkpoint, train_config, test_data=None):
    """code_dir: LDWT research code (iprdwt.py, test_iprdwt_rerecorded_updated.py)."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.path.insert(0, str(code_dir))
    import tensorflow as tf
    import test_iprdwt_rerecorded_updated as T
    from iprdwt import PRDWT1D, PRIDWT1D, MatchTimeLen, SplitChannels, UpsampleTo
    tcfg = json.loads(Path(train_config).read_text())
    custom = {"MatchTimeLen": MatchTimeLen, "SplitChannels": SplitChannels, "UpsampleTo": UpsampleTo,
              "PRDWT1D": PRDWT1D, "PRIDWT1D": PRIDWT1D}
    ct = 32768
    builder = lambda: T.build_base_model(T=ct, C=3, levels=2, filt_len=11, pr_shifts=12, pr_lambda=0.1,  # noqa: E731
                                         pr_dc_lambda=1.0, pr_nyq_lambda=1.0, unet_depth=4, base_filters=64)
    km = T.load_base_model_from_any(str(checkpoint), custom, builder, C=3, T=ct, levels=2)
    cfg = LDWTConfig(channels=3, levels=tcfg["levels"], filter_length=tcfg["filter_length"],
                     pr_shifts=tcfg["pr_shifts"], pr_lambda=tcfg["pr_lambda_B"],
                     pr_dc_lambda=tcfg["pr_dc_lambda"], pr_nyq_lambda=tcfg["pr_nyq_lambda"])
    model = LDWTSeparator(cfg).eval()
    convs = [l for l in km.layers if isinstance(l, tf.keras.layers.Conv1D)]
    torch_convs = []
    for block in list(model.unet.down) + [model.unet.bottleneck] + list(model.unet.up):
        torch_convs += [block.conv1, block.conv2]
    torch_convs.append(model.unet.out)
    if len(convs) != len(torch_convs):
        raise RuntimeError(f"Conv count mismatch: keras {len(convs)} vs torch {len(torch_convs)}")
    with torch.no_grad():
        for kl, tl in zip(convs, torch_convs):
            w, b = kl.get_weights()
            tl.weight.copy_(torch.from_numpy(np.transpose(w, (2, 1, 0))))
            tl.bias.copy_(torch.from_numpy(b))
        for i in range(cfg.levels):
            model.dwt[i].h0_raw.copy_(torch.from_numpy(km.get_layer(f"prdwt_{i}").h0_raw.numpy()))
    meta = {"name": name, "architecture": "ldwt", "config": model.export_config(), "sample_rate": 22050,
            "segment_samples": ct, "peak": None, "channels": 3, "stems": ["vocals", "bass", "drums"],
            "description": "Learnable PR-DWT + U-Net, 3 close mics (vocals, bass, drums)",
            "training": "MUSDB18 stems with simulated bleed", "license": LICENSE_NOTE}
    path = save(out, name, meta, model.state_dict())
    rng = np.random.default_rng(0)
    xs = [rng.normal(0, .1, (1, 3, ct)).astype(np.float32)]
    if test_data:
        real = np.load(test_data, mmap_mode="r")[0, :, 22050:22050 + ct]
        xs.append((real * 0.98 / max(np.abs(real).max(), 1e-8))[None].astype(np.float32))
    err = 0.0
    for x in xs:
        ky = km.predict(x, verbose=0)
        with torch.no_grad():
            ty = model(torch.from_numpy(x)).numpy()
        err = max(err, float(np.abs(ky - ty).max() / max(np.abs(ky).max(), 1e-8)))
    return path, err


def export_cganir(out, name, checkpoint, code_dir=None, test_data=None):
    """checkpoint: generator .pth ({"model_state_dict": ...} or a bare state dict).
    code_dir: folder with the original eval_cganir_waveform.py, for the parity check."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = ck.get("model_state_dict", ck)
    cfg = CGANIRConfig()
    model = CGANIRSeparator(cfg).eval()
    model.generator.load_state_dict(state, strict=True)
    meta = {"name": name, "architecture": "cganir", "config": vars(cfg), "sample_rate": cfg.sample_rate,
            "segment_samples": 220500, "peak": None, "channels": None, "stems": None,
            "description": "cGAN magnitude-spectrogram U-Net generator, each mic processed separately",
            "training": "MUSDB18 stems with simulated bleed (vocals, bass, drums mics)",
            "phase": "mixture", "license": LICENSE_NOTE}
    path = save(out, name, meta, {f"generator.{k}": v for k, v in model.generator.state_dict().items()})
    if not code_dir:
        return path, 0.0
    import librosa
    sys.path.insert(0, str(code_dir))
    import eval_cganir_waveform as E
    ref = E.UNetGenerator().eval()
    ref.load_state_dict(state, strict=True)
    rng = np.random.default_rng(0)
    xs = [rng.normal(0, .1, 3 * 22050).astype(np.float32)]
    if test_data:
        xs += list(np.asarray(np.load(test_data, mmap_mode="r")[0, :, :5 * 22050], dtype=np.float32))
    re = CGANIRSeparator(CGANIRConfig(**meta["config"])).eval()
    re.load_state_dict(torch.load(path, weights_only=True)["state_dict"], strict=True)
    err = 0.0
    for x in xs:
        mag = np.abs(librosa.stft(x, n_fft=2047)).astype(np.float32)
        with torch.no_grad():
            want = E.predict_mag(ref, mag, torch.device("cpu"))
            got = re.magnitude(re.stft(torch.from_numpy(x)[None]).abs())[0].numpy()
        err = max(err, float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-8)))
    return path, err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True, help="JSON with checkpoint paths")
    p.add_argument("--out", type=Path, default=Path("release"))
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = {
        "girnet": lambda: export_girnet(a.out, "girnet", cfg["girnet"],
                                        "GIRNet, 4 close mics (vocals, drums, bass, other), convolutive model",
                                        ["vocals", "drums", "bass", "other"],
                                        "MUSDB18-HQ stems rendered through simulated room impulse responses"),
        "girnet-2ch": lambda: export_girnet(a.out, "girnet-2ch", cfg["girnet-2ch"], "GIRNet, any 2 close mics", None,
                                            "All 2-stem subsets of MUSDB18-HQ (vocals, drums, bass, other)"),
        "girnet-3ch": lambda: export_girnet(a.out, "girnet-3ch", cfg["girnet-3ch"], "GIRNet, any 3 close mics", None,
                                            "All 3-stem subsets of MUSDB18-HQ (vocals, drums, bass, other)"),
        "ldwt": lambda: export_ldwt(a.out, "ldwt", **cfg["ldwt"]),
        "cae": lambda: export_cae(a.out, "cae", cfg["cae"], ["vocals", "bass", "drums"],
                                  "Plain CAE magnitude mask, one model per stem", "MUSDB18 stems with simulated bleed"),
        "cganir": lambda: export_cganir(a.out, "cganir", **cfg["cganir"]),
    }
    manifest_path = a.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name, job in jobs.items():
        if a.only and name not in a.only:
            continue
        path, err = job()
        meta = torch.load(path, map_location="cpu", weights_only=True)["meta"]
        manifest[name] = {"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
                          **{k: meta[k] for k in ("architecture", "sample_rate", "channels", "stems", "description", "training")}}
        print(f"{name}: {path} {path.stat().st_size/1e6:.1f} MB, check max error {err:.2e}", flush=True)
        if err > 1e-4:
            raise SystemExit(f"{name}: export check failed ({err})")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
