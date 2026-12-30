"""Learnable perfect-reconstruction DWT front end + 1-D U-Net (LDWT), PyTorch.

Port of ``build_pr_dwt_unet`` from the LearnableDWT_FrontEnds research code
(originally Keras). TensorFlow "SAME" padding, nearest-neighbour upsampling
and crop/pad alignment are reproduced exactly, so converted Keras weights give
the same output (see ``tests/test_pretrained.py`` and ``tools/convert_ldwt.py``).

Input/output: ``(batch, channels, time)``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class LDWTConfig:
    channels: int = 3
    levels: int = 2
    filter_length: int = 11
    unet_depth: int = 4
    base_filters: int = 64
    kernel_size: int = 9
    pr_shifts: int = 12
    pr_lambda: float = 0.1
    pr_dc_lambda: float = 1.0
    pr_nyq_lambda: float = 1.0

    def validate(self) -> None:
        if self.filter_length % 2 == 0:
            raise ValueError("filter_length must be odd")
        if self.channels < 1 or self.levels < 1 or self.unet_depth < 1:
            raise ValueError("channels, levels and unet_depth must be positive")


def _same_pad(x: Tensor, kernel: int, stride: int) -> Tensor:
    """TensorFlow 'SAME' padding along the last axis."""
    n = x.shape[-1]
    out = math.ceil(n / stride)
    total = max((out - 1) * stride + kernel - n, 0)
    return F.pad(x, (total // 2, total - total // 2))


def _match_len(x: Tensor, n: int) -> Tensor:
    """Crop to min length, then zero-pad on the right to ``n`` samples."""
    x = x[..., :n]
    return F.pad(x, (0, n - x.shape[-1])) if x.shape[-1] < n else x


def _upsample_to(x: Tensor, n: int) -> Tensor:
    r = max(1, -(-n // max(1, x.shape[-1])))
    return _match_len(torch.repeat_interleave(x, r, dim=-1), n)


def _qmf_highpass(h0: Tensor) -> Tensor:
    sign = torch.ones_like(h0)
    sign[1::2] = -1.0
    return sign * torch.flip(h0, dims=[0])


class PRDWT1D(nn.Module):
    """Learnable orthonormal-style analysis filter bank (one lowpass, QMF highpass)."""

    def __init__(self, filter_length: int):
        super().__init__()
        self.h0_raw = nn.Parameter(torch.randn(filter_length) * 0.05)

    def h0(self) -> Tensor:
        return self.h0_raw / (self.h0_raw.norm() + 1e-8)

    def _conv(self, x: Tensor, h: Tensor, stride: int) -> Tensor:
        c = x.shape[1]
        w = h.view(1, 1, -1).expand(c, 1, -1).to(x.dtype)
        return F.conv1d(_same_pad(x, h.numel(), stride), w, stride=stride, groups=c)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h0 = self.h0()
        return self._conv(x, h0, 2), self._conv(x, _qmf_highpass(h0), 2)

    def inverse(self, a: Tensor, d: Tensor) -> Tensor:
        h0 = self.h0()
        g0, g1 = torch.flip(h0, [0]), torch.flip(_qmf_highpass(h0), [0])
        def up(z):
            out = torch.zeros(*z.shape[:-1], 2 * z.shape[-1], dtype=z.dtype, device=z.device)
            out[..., ::2] = z
            return out
        return self._conv(up(a), g0, 1) + self._conv(up(d), g1, 1)

    def pr_penalty(self, shifts: int, dc_lambda: float, nyq_lambda: float) -> Tensor:
        """Near-perfect-reconstruction regulariser used during training."""
        h = self.h0()
        n = h.numel()
        loss = (h.square().sum() - 1.0).square()
        for m in range(1, shifts + 1):
            k = 2 * m
            if k < n:
                loss = loss + (h[k:] * h[:-k]).sum().square()
        if dc_lambda > 0:
            loss = loss + dc_lambda * (h.sum() - math.sqrt(2.0)).square()
        if nyq_lambda > 0:
            sign = torch.ones_like(h)
            sign[1::2] = -1.0
            loss = loss + nyq_lambda * (sign * h).sum().square()
        return loss


class _ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, k: int):
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv1d(cin, cout, k)
        self.conv2 = nn.Conv1d(cout, cout, k)

    def forward(self, x: Tensor) -> Tensor:
        x = F.leaky_relu(self.conv1(_same_pad(x, self.k, 1)), 0.2)
        return F.leaky_relu(self.conv2(_same_pad(x, self.k, 1)), 0.2)


def _avg_pool_same(x: Tensor) -> Tensor:
    if x.shape[-1] % 2:
        # Keras 'same' average pooling: last window averages the valid sample only.
        x = torch.cat([x, x[..., -1:]], dim=-1)
    return F.avg_pool1d(x, 2, 2)


class UNet1D(nn.Module):
    def __init__(self, channels: int, depth: int, base: int, k: int):
        super().__init__()
        widths = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList()
        cin = channels
        for w in widths:
            self.down.append(_ConvBlock(cin, w, k))
            cin = w
        self.bottleneck = _ConvBlock(cin, base * 2 ** depth, k)
        self.up = nn.ModuleList()
        cin = base * 2 ** depth
        for w in reversed(widths):
            self.up.append(_ConvBlock(cin + w, w, k))
            cin = w
        self.out = nn.Conv1d(cin, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        skips, h = [], x
        for block in self.down:
            h = block(h)
            skips.append(h)
            h = _avg_pool_same(h)
        h = self.bottleneck(h)
        for block, skip in zip(self.up, reversed(skips)):
            h = _match_len(torch.repeat_interleave(h, 2, dim=-1), skip.shape[-1])
            h = block(torch.cat([h, skip], dim=1))
        return self.out(h)


class LDWTSeparator(nn.Module):
    """Multichannel interference reduction in a learnable wavelet domain."""

    def __init__(self, config: LDWTConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.dwt = nn.ModuleList(PRDWT1D(config.filter_length) for _ in range(config.levels))
        self.unet = UNet1D(config.channels * (config.levels + 1), config.unet_depth,
                           config.base_filters, config.kernel_size)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1] != self.config.channels:
            raise ValueError(f"Expected (B,{self.config.channels},T), got {tuple(x.shape)}")
        n = x.shape[-1]
        approx, details = x, []
        for dwt in self.dwt:
            approx, d = dwt(approx)
            details.append(d)
        low = approx.shape[-1]
        feat = torch.cat([_upsample_to(d, low) for d in details] + [approx], dim=1)
        parts = torch.split(self.unet(feat), self.config.channels, dim=1)
        recon = parts[-1]
        for i in reversed(range(self.config.levels)):
            detail = _upsample_to(parts[i], details[i].shape[-1])
            recon = self.dwt[i].inverse(recon, detail)
        return _match_len(recon, n)

    def pr_penalty(self) -> Tensor:
        c = self.config
        return sum(d.pr_penalty(c.pr_shifts, c.pr_dc_lambda, c.pr_nyq_lambda) for d in self.dwt)

    def export_config(self) -> dict:
        return asdict(self.config)
