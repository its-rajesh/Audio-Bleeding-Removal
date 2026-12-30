"""Fine-tuning of pretrained GIRNet / LDWT / CAE models on paired recordings.

Each training pair is a bleeding multitrack recording ``(channels, samples)``
and its clean targets of the same shape and channel order. If you only have
clean multitracks, create pairs with ``cleanbleed.simulate_bleed``.

Losses follow the original training recipes:
  * GIRNet: -SI-SDR + L1 + 0.1 multi-resolution STFT (+ 5 x bleed-graph loss if
    ``bleed_matrices`` are given, e.g. from ``simulate_bleed``);
  * LDWT: -SI-SDR + pr_lambda x near-perfect-reconstruction penalty + 0.05 x HF hinge;
  * CAE: L1 magnitude + L1 log1p-magnitude, per stem.
  * cGANIR: same magnitude losses on the generator (the critic is not released).
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .audio import load_audio, resample, validate_audio


# ------------------------------------------------------------------- losses
def si_sdr_torch(target, estimate, eps=1e-8):
    target = target - target.mean(-1, keepdim=True)
    estimate = estimate - estimate.mean(-1, keepdim=True)
    scale = (estimate * target).sum(-1, keepdim=True) / target.square().sum(-1, keepdim=True).clamp_min(eps)
    proj = scale * target
    noise = estimate - proj
    return 10 * torch.log10(proj.square().sum(-1).clamp_min(eps) / noise.square().sum(-1).clamp_min(eps))


def _mrstft(target, estimate, sizes=(512, 1024, 2048)):
    t, e = target.flatten(0, 1), estimate.flatten(0, 1)
    sizes = [n for n in sizes if n < t.shape[-1]] or [max(16, t.shape[-1] // 4)]
    total = 0.0
    for n in sizes:
        w = torch.hann_window(n, device=t.device, dtype=t.dtype)
        tm = torch.stft(t, n, n // 4, n, window=w, return_complex=True).abs().clamp_min(1e-7)
        em = torch.stft(e, n, n // 4, n, window=w, return_complex=True).abs().clamp_min(1e-7)
        total = total + (em - tm).norm() / tm.norm().clamp_min(1e-7) + F.l1_loss(em.log(), tm.log())
    return total / len(sizes)


def _graph_loss(pred, target, floor_db=-60.0):
    c = target.shape[-1]
    mask = ~torch.eye(c, dtype=torch.bool, device=target.device).expand_as(target)
    floor = 10 ** (floor_db / 20)
    p = 20 * torch.log10(pred.float().clamp_min(floor))
    t = 20 * torch.log10(target.float().clamp_min(floor))
    return F.mse_loss(p[mask] / 40, t[mask] / 40)


def _loss(model, x, y, A=None, weights=None):
    w = {"sisdr": 1.0, "l1": 1.0, "mrstft": 0.1, "adjacency": 5.0, "pr": None, "hf": 0.05, **(weights or {})}
    arch = model.architecture
    net = model.net
    if arch == "cae":
        total, terms = 0.0, {}
        for i, s in enumerate(net.stems):
            z, m = net.models[s].mask(x[:, i])
            c = net.models[s].config
            win = torch.hann_window(c.n_fft, device=x.device, dtype=x.dtype)
            ymag = torch.stft(y[:, i], c.n_fft, c.hop, c.n_fft, window=win, center=True,
                              return_complex=True).abs()
            pred = m * (z.abs() + 1e-8)
            total = total + F.l1_loss(pred, ymag) + F.l1_loss(torch.log1p(pred), torch.log1p(ymag))
        total = total / len(net.stems)
        return total, {"loss": float(total.detach())}
    if arch == "cganir":
        b, ch, n = x.shape
        xs, ys = net.stft(x.reshape(b * ch, n)), net.stft(y.reshape(b * ch, n))
        pred, ymag = net.magnitude(xs.abs()), ys.abs()
        total = F.l1_loss(pred, ymag) + F.l1_loss(torch.log1p(pred.clamp_min(0)), torch.log1p(ymag))
        return total, {"loss": float(total.detach())}
    if arch == "girnet":
        out = net(x)
        est = out["estimate"].float()
        terms = {"sisdr": -si_sdr_torch(y, est).mean(), "l1": F.l1_loss(est, y), "mrstft": _mrstft(y, est)}
        if A is not None:
            terms["adjacency"] = _graph_loss(out["adjacency"], A)
    elif arch == "ldwt":
        est = net(x)
        pr = net.config.pr_lambda if w["pr"] is None else w["pr"]
        dy, dx = est[..., 1:] - est[..., :-1], x[..., 1:] - x[..., :-1]
        hf = F.relu(0.5 - dy.square().mean(-1) / (dx.square().mean(-1) + 1e-8)).mean()
        terms = {"sisdr": -si_sdr_torch(y, est).mean(), "pr": net.pr_penalty(), "hf": hf}
        w = {**w, "pr": pr}
    else:
        raise ValueError(arch)
    total = sum(w[k] * v for k, v in terms.items())
    return total, {"loss": float(total.detach()), **{k: float(v.detach()) for k, v in terms.items()}}


# --------------------------------------------------------------------- data
def _as_items(data, sample_rate, name):
    """List of (channels, samples) float arrays and their sample rate."""
    if isinstance(data, np.ndarray) and data.ndim == 3:
        data = list(data)
    elif isinstance(data, np.ndarray) or isinstance(data, (str,)) or hasattr(data, "__fspath__"):
        data = [data]
    items, rates = [], []
    for d in data:
        if isinstance(d, np.ndarray):
            if sample_rate is None:
                raise ValueError(f"sample_rate is required for array {name}")
            items.append(validate_audio(d))
            rates.append(sample_rate)
        else:
            x, sr = load_audio(d)
            items.append(x)
            rates.append(sr)
    return items, rates


class _Pairs:
    def __init__(self, xs, ys, mats, segment, rng, peak=None):
        self.xs, self.ys, self.mats, self.segment, self.rng, self.peak = xs, ys, mats, segment, rng, peak

    def _norm(self, x, y):
        if self.peak is None:
            return x, y
        m = float(np.max(np.abs(x)))
        g = self.peak / m if m > 1e-8 else 1.0
        return x * g, y * g

    def crop(self, i, start=None):
        x, y, n = self.xs[i], self.ys[i], self.segment
        if x.shape[-1] < n:
            pad = ((0, 0), (0, n - x.shape[-1]))
            return self._norm(np.pad(x, pad), np.pad(y, pad))
        if start is None:
            for _ in range(10):
                start = int(self.rng.integers(0, x.shape[-1] - n + 1))
                if np.mean(np.abs(y[:, start:start + n])) > 1e-4:
                    break
        return self._norm(x[:, start:start + n], y[:, start:start + n])

    def batch(self, size):
        idx = self.rng.integers(0, len(self.xs), size)
        xb, yb = zip(*(self.crop(i) for i in idx))
        A = None if self.mats is None else np.stack([self.mats[i] for i in idx])
        return np.stack(xb), np.stack(yb), A

    def fixed(self, per_item=4):
        out = []
        for i, x in enumerate(self.xs):
            starts = [0] if x.shape[-1] <= self.segment else \
                np.linspace(0, x.shape[-1] - self.segment, per_item).astype(int)
            for s in starts:
                xc, yc = self.crop(i, int(s))
                out.append((xc, yc, None if self.mats is None else self.mats[i]))
        return out


# ----------------------------------------------------------------- finetune
def finetune(model, mixtures, targets, sample_rate=None, *, epochs=10, steps_per_epoch=100,
             batch_size=2, segment_seconds=None, lr=3e-5, weight_decay=1e-5, val_fraction=0.1,
             val_mixtures=None, val_targets=None, patience=5, grad_clip=5.0, freeze=(),
             bleed_matrices=None, loss_weights=None, amp=False, device=None, seed=0,
             save_best=None, verbose=True):
    """Fine-tune ``model`` (a ``PretrainedModel``) in place; return the history.

    mixtures, targets : array (C,T) or (N,C,T), a list of arrays, or a list of
        audio paths (each a multichannel file, or a list of ordered mono files).
        Targets must match mixtures in shape and channel order.
    sample_rate : required for array input; files use their own rate. Everything
        is resampled to the network's native rate.
    segment_seconds : training crop length (default: the model's training crop).
    val_mixtures, val_targets : optional held-out pairs. Otherwise, with >= 5
        items ``val_fraction`` of the items is held out; with fewer, the last
        ``val_fraction`` of every recording is held out in time.
    freeze : parameter-name prefixes to keep fixed, e.g. ``("encoder",)`` for
        GIRNet or ``("dwt",)`` for LDWT. List names with ``model.net.named_parameters()``.
    bleed_matrices : optional (N, C, C) amplitude matrices (GIRNet graph supervision).
    save_best : optional path; the best model is written there after each improvement.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    xs, xr = _as_items(mixtures, sample_rate, "mixtures")
    ys, yr = _as_items(targets, sample_rate, "targets")
    if len(xs) != len(ys):
        raise ValueError(f"Got {len(xs)} mixtures but {len(ys)} targets")
    for i, (x, y) in enumerate(zip(xs, ys)):
        if x.shape != y.shape or xr[i] != yr[i]:
            raise ValueError(f"Pair {i}: mixture {x.shape}@{xr[i]} vs target {y.shape}@{yr[i]}")
        if model.channels is not None and len(x) != model.channels:
            raise ValueError(f"Pair {i} has {len(x)} tracks; {model.name} expects {model.channels}")
    sr = model.sample_rate
    xs = [resample(x, r, sr) for x, r in zip(xs, xr)]
    ys = [resample(y, r, sr) for y, r in zip(ys, xr)]
    mats = None if bleed_matrices is None else [np.asarray(m, np.float32) for m in bleed_matrices]
    if mats is not None and (len(mats) != len(xs) or model.architecture != "girnet"):
        raise ValueError("bleed_matrices need one (C,C) matrix per pair and a GIRNet model")
    segment = model.segment_samples if segment_seconds is None else round(segment_seconds * sr)
    if model.architecture == "girnet":
        segment = max(16, segment // 16 * 16)

    if val_mixtures is not None:
        vx, vr = _as_items(val_mixtures, sample_rate, "val_mixtures")
        vy, _ = _as_items(val_targets, sample_rate, "val_targets")
        vx = [resample(v, r, sr) for v, r in zip(vx, vr)]
        vy = [resample(v, r, sr) for v, r in zip(vy, vr)]
        tx, ty, tm, vm = xs, ys, mats, None
    elif len(xs) >= 5:
        order = rng.permutation(len(xs))
        nv = max(1, round(val_fraction * len(xs)))
        v, t = order[:nv], order[nv:]
        tx, ty, vx, vy = [xs[i] for i in t], [ys[i] for i in t], [xs[i] for i in v], [ys[i] for i in v]
        tm = None if mats is None else [mats[i] for i in t]
        vm = None if mats is None else [mats[i] for i in v]
    else:
        cut = [round(x.shape[-1] * (1 - val_fraction)) for x in xs]
        tx = [x[:, :c] for x, c in zip(xs, cut)]
        ty = [y[:, :c] for y, c in zip(ys, cut)]
        vx = [x[:, c:] for x, c in zip(xs, cut)]
        vy = [y[:, c:] for y, c in zip(ys, cut)]
        tm = vm = mats
    train = _Pairs(tx, ty, tm, segment, rng, model.input_peak)
    val = _Pairs(vx, vy, vm, segment, np.random.default_rng(seed + 1), model.input_peak).fixed()

    if device is not None:
        model.to(device)
    dev = model.device
    net = model.net
    frozen = tuple(freeze)
    params = []
    for name, p in net.named_parameters():
        p.requires_grad_(not name.startswith(frozen) if frozen else True)
        if p.requires_grad:
            params.append(p)
    if not params:
        raise ValueError("freeze= left no trainable parameters")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2, min_lr=lr * 0.01)
    use_amp = bool(amp) and dev.type == "cuda"
    t_ = lambda a: None if a is None else torch.from_numpy(np.asarray(a, np.float32)).to(dev)  # noqa: E731

    def evaluate():
        net.eval()
        losses, gains = [], []
        with torch.no_grad():
            for i in range(0, len(val), batch_size):
                chunk = val[i:i + batch_size]
                x = t_(np.stack([c[0] for c in chunk]))
                y = t_(np.stack([c[1] for c in chunk]))
                A = None if chunk[0][2] is None else t_(np.stack([c[2] for c in chunk]))
                loss, _ = _loss(model, x, y, A, loss_weights)
                est = model._forward(x)[0].float()
                gains.append((si_sdr_torch(y, est) - si_sdr_torch(y, x)).mean().item())
                losses.append(float(loss))
        return float(np.mean(losses)), float(np.mean(gains))

    best_loss, best_si, _ = (*evaluate(), None)
    best_state = copy.deepcopy(net.state_dict())
    history = [{"epoch": 0, "train_loss": math.nan, "val_loss": best_loss, "val_si_sdr_improvement": best_si}]
    if verbose:
        print(f"[{model.name}] pretrained: val loss {best_loss:.4f}, val SI-SDRi {best_si:+.2f} dB "
              f"({len(tx)} train / {len(val)} val crops of {segment/sr:.2f} s, device {dev})")
    bad = 0
    for epoch in range(1, epochs + 1):
        net.train()
        t0, run = time.time(), []
        for _ in range(steps_per_epoch):
            xb, yb, Ab = train.batch(batch_size)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, _ = _loss(model, t_(xb), t_(yb), t_(Ab), loss_weights)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            run.append(float(loss))
        vl, vsi = evaluate()
        sched.step(vl)
        improved = vl < best_loss
        if improved:
            best_loss, best_si, bad = vl, vsi, 0
            best_state = copy.deepcopy(net.state_dict())
            if save_best:
                model.save_pretrained(save_best)
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": float(np.mean(run)) if run else math.nan,
                        "val_loss": vl, "val_si_sdr_improvement": vsi, "lr": opt.param_groups[0]["lr"],
                        "seconds": time.time() - t0})
        if verbose:
            print(f"[{model.name}] epoch {epoch}: train {history[-1]['train_loss']:.4f} | val {vl:.4f} | "
                  f"val SI-SDRi {vsi:+.2f} dB{' *' if improved else ''} ({history[-1]['seconds']:.0f} s)")
        if bad >= patience:
            break
    net.load_state_dict(best_state)
    for p in net.parameters():
        p.requires_grad_(True)
    net.eval()
    model.meta = {**model.meta, "finetuned_from": model.meta.get("finetuned_from", model.name),
                  "finetune": {"epochs_run": history[-1]["epoch"], "best_val_loss": best_loss,
                               "best_val_si_sdr_improvement": best_si, "lr": lr, "segment_samples": segment,
                               "train_items": len(tx), "frozen": list(frozen)}}
    return history
