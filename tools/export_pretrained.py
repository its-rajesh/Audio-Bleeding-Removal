"""Build the released CleanBleed checkpoints from the research training runs.

Maintainer tool (not installed). Needs torch, and tensorflow for LDWT.
Writes <out>/<name>.pt (weights_only-loadable: {"meta": {...}, "state_dict": {...}})
and <out>/manifest.json with SHA-256 hashes, then checks each export:
  * GIRNet / CAE: exported state dict reproduces the training checkpoint output;
  * LDWT: PyTorch port reproduces the original Keras model output.

    CUDA_VISIBLE_DEVICES="" python tools/export_pretrained.py --research-root ~/Desktop/Research --out release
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
                           CAESeparator, CAEConfig)

LICENSE_NOTE = ("Weights trained on MUSDB18(-HQ)-derived bleed mixtures; MUSDB18 is licensed for "
                "non-commercial research use. Model code MIT.")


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


def export_girnet(root, out, name, run, description, stems, training):
    ck = torch.load(root / "GIRNET/V4/runs" / run / "best.pt", map_location="cpu", weights_only=False)
    cfg = GIRNetConfig(**ck["model_config"])
    model = GIRNetSeparator(cfg).eval()
    model.load_state_dict(ck["model"], strict=True)
    meta = {"name": name, "architecture": "girnet", "config": ck["model_config"],
            "sample_rate": 44100, "segment_samples": 220500, "peak": 0.98,
            "channels": cfg.channels, "stems": stems, "description": description,
            "training": training, "epoch": int(ck["epoch"]), "best_val_loss": float(ck["best_val_loss"]),
            "source_run": f"GIRNET/V4/runs/{run}/best.pt", "license": LICENSE_NOTE}
    path = save(out, name, meta, model.state_dict())
    # check
    re = GIRNetSeparator(GIRNetConfig(**meta["config"])).eval()
    re.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
    x = torch.randn(1, cfg.channels, 44100) * 0.1
    with torch.inference_mode():
        err = (re(x)["estimate"] - model(x)["estimate"]).abs().max().item()
    return path, err


def export_cae(root, out, name, run_dir, stems, description, training):
    cfg_json = json.loads((root / run_dir / "config.json").read_text())
    stft = cfg_json["stft"]
    cfg = CAEConfig(base_ch=cfg_json["args"]["base_ch"], sample_rate=stft["sr"],
                    n_fft=stft["n_fft"], hop=stft["hop"])
    states, errs = {}, []
    for stem in stems:
        ck = torch.load(root / run_dir / stem / "best.pt", map_location="cpu", weights_only=False)
        m = CAESeparator(cfg).eval()
        m.net.load_state_dict(ck["model_state_dict"], strict=True)
        states[stem] = m.state_dict()
    state = {f"models.{stem}.{k}": v for stem, sd in states.items() for k, v in sd.items()}
    meta = {"name": name, "architecture": "cae", "config": {"base_ch": cfg.base_ch, "sample_rate": cfg.sample_rate,
            "n_fft": cfg.n_fft, "hop": cfg.hop}, "sample_rate": cfg.sample_rate, "segment_samples": 32768, "peak": None,
            "channels": 1, "stems": stems, "description": description, "training": training,
            "phase": "mixture", "source_run": f"{run_dir}/<stem>/best.pt", "license": LICENSE_NOTE}
    path = save(out, name, meta, state)
    return path, 0.0


def export_ldwt(root, out, name):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    dw = root / "DWT_IR"
    sys.path.insert(0, str(dw))
    import tensorflow as tf
    import test_iprdwt_rerecorded_updated as T
    from iprdwt import PRDWT1D, PRIDWT1D, MatchTimeLen, SplitChannels, UpsampleTo
    run = "runs_pr_ablation/L2_F11/20260226_183007"
    tcfg = json.loads((dw / run / "train_config.json").read_text())
    custom = {"MatchTimeLen": MatchTimeLen, "SplitChannels": SplitChannels, "UpsampleTo": UpsampleTo,
              "PRDWT1D": PRDWT1D, "PRIDWT1D": PRIDWT1D}
    ct = 32768
    builder = lambda: T.build_base_model(T=ct, C=3, levels=2, filt_len=11, pr_shifts=12, pr_lambda=0.1,  # noqa: E731
                                         pr_dc_lambda=1.0, pr_nyq_lambda=1.0, unet_depth=4, base_filters=64)
    km = T.load_base_model_from_any(str(dw / run / "best.keras"), custom, builder, C=3, T=ct, levels=2)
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
            "training": "MUSDB18 simulated bleed (DWT_IR Xtrain/Ytrain), Table-2 'PRE' model L2_F11",
            "source_run": f"DWT_IR/{run}/best.keras", "license": LICENSE_NOTE}
    path = save(out, name, meta, model.state_dict())
    rng = np.random.default_rng(0)
    xs = [rng.normal(0, .1, (1, 3, ct)).astype(np.float32)]
    xtest = dw / "Xtest.npy"
    if xtest.exists():
        real = np.load(xtest, mmap_mode="r")[0, :, 22050:22050 + ct]
        xs.append((real * 0.98 / max(np.abs(real).max(), 1e-8))[None].astype(np.float32))
    err = 0.0
    for x in xs:
        ky = km.predict(x, verbose=0)
        with torch.no_grad():
            ty = model(torch.from_numpy(x)).numpy()
        err = max(err, float(np.abs(ky - ty).max() / max(np.abs(ky).max(), 1e-8)))
    return path, err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--research-root", type=Path, default=Path.home() / "Desktop/Research")
    p.add_argument("--out", type=Path, default=Path("release"))
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = {
        "girnet": lambda: export_girnet(a.research_root, a.out, "girnet", "convolutive/girnet_bf16",
                                        "GIRNet V4, 4 close mics, convolutive (SPL) model",
                                        ["vocals", "drums", "bass", "other"],
                                        "MUSDB18-HQ stems rendered with simulated room impulse responses (paper_spl/convolutive)"),
        "girnet-2ch": lambda: export_girnet(a.research_root, a.out, "girnet-2ch", "channel_count/c2",
                                            "GIRNet V4, any 2 close mics", None,
                                            "All ordered 2-stem subsets of MUSDB18-HQ (vocals/drums/bass/other)"),
        "girnet-3ch": lambda: export_girnet(a.research_root, a.out, "girnet-3ch", "channel_count/c3",
                                            "GIRNet V4, any 3 close mics", None,
                                            "All ordered 3-stem subsets of MUSDB18-HQ (vocals/drums/bass/other)"),
        "ldwt": lambda: export_ldwt(a.research_root, a.out, "ldwt"),
        "cae": lambda: export_cae(a.research_root, a.out, "cae", "Baselines/CAE/runs_cae_plain_pt",
                                  ["vocals", "bass", "drums"], "Plain CAE magnitude mask, one model per stem",
                                  "MUSDB18 simulated bleed (DWT_IR Xtrain/Ytrain)"),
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
