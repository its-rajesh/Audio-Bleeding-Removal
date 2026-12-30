"""Plain convolutional autoencoder (CAE) magnitude-mask baseline, one model per stem.

Same architecture as Baselines/CAE/train_cae_plain_pytorch.py: log1p magnitude
STFT in, sigmoid mask out (n_fft 2048, hop 512, 22.05 kHz in the released weights).
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CAEConfig:
    base_ch: int = 16
    sample_rate: int = 22050
    n_fft: int = 2048
    hop: int = 512


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride=(2, 2)):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DeconvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(cin, cout, kernel_size=4, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, target_hw=None):
        x = self.deconv(x)
        if target_hw is not None and x.shape[-2:] != target_hw:
            x = F.interpolate(x, size=target_hw, mode='bilinear', align_corners=False)
        return self.act(self.bn(x))


class PlainCAE(nn.Module):
    """4 encoder + 4 decoder layers, no skip connections."""
    def __init__(self, base_ch=16):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.e1 = ConvBlock(1, c1)
        self.e2 = ConvBlock(c1, c2)
        self.e3 = ConvBlock(c2, c3)
        self.e4 = ConvBlock(c3, c4)
        self.d4 = DeconvBlock(c4, c3)
        self.d3 = DeconvBlock(c3, c2)
        self.d2 = DeconvBlock(c2, c1)
        self.d1 = nn.ConvTranspose2d(c1, 1, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        in_hw = x.shape[-2:]
        x = self.e1(x)
        x = self.e2(x)
        x = self.e3(x)
        x = self.e4(x)
        x = self.d4(x)
        x = self.d3(x)
        x = self.d2(x)
        x = self.d1(x)
        if x.shape[-2:] != in_hw:
            x = F.interpolate(x, size=in_hw, mode='bilinear', align_corners=False)
        return torch.sigmoid(x)


class CAESeparator(nn.Module):
    """Single-microphone CAE: waveform (B, 1, T) -> waveform (B, 1, T), mixture phase."""

    def __init__(self, config: CAEConfig):
        super().__init__()
        self.config = config
        self.net = PlainCAE(config.base_ch)

    def _stft(self, x):
        c = self.config
        win = torch.hann_window(c.n_fft, device=x.device, dtype=x.dtype)
        return torch.stft(x, c.n_fft, c.hop, c.n_fft, window=win, center=True, return_complex=True)

    def mask(self, x):
        """Return (mixture STFT, magnitude mask) for x of shape (B, T)."""
        z = self._stft(x)
        mag = torch.nan_to_num(z.abs())
        m = torch.clamp(self.net(torch.log1p(mag).unsqueeze(1)), 0.0, 1.0).squeeze(1)
        return z, m

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError(f"Expected (B,1,T), got {tuple(x.shape)}")
        c = self.config
        z, m = self.mask(x[:, 0])
        win = torch.hann_window(c.n_fft, device=x.device, dtype=x.dtype)
        y = torch.istft(z * m, c.n_fft, c.hop, c.n_fft, window=win, center=True, length=x.shape[-1])
        return y.unsqueeze(1)

    def export_config(self):
        return asdict(self.config)
