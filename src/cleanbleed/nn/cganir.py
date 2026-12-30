"""cGANIR generator: conditional-GAN magnitude-spectrogram U-Net, applied per microphone.

The released generator was trained adversarially (critic on concatenated
bleeding/clean magnitudes) to map the magnitude STFT of a bleeding close-mic
track to the magnitude STFT of its clean source. Only the generator is needed
for inference and fine-tuning.

STFT: n_fft 2047 (1024 bins), hop 511, periodic Hann, centred with zero padding,
which matches ``librosa.stft(x, n_fft=2047)`` used in training. The waveform is
rebuilt with the phase of the bleeding input (the clean phase is not available
at inference time).
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CGANIRConfig:
    sample_rate: int = 22050
    n_fft: int = 2047
    hop: int = 511
    base_ch: int = 64


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNetGenerator(nn.Module):
    """3-level U-Net with a dilated bottleneck; (B,1,F,T) magnitude in and out."""

    def __init__(self, c: int = 64):
        super().__init__()
        self.enc1, self.pool1 = _block(1, c), nn.MaxPool2d(2)
        self.enc2, self.pool2 = _block(c, 2 * c), nn.MaxPool2d(2)
        self.enc3, self.pool3 = _block(2 * c, 4 * c), nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(4 * c, 8 * c, 3, padding=2, dilation=2), nn.BatchNorm2d(8 * c), nn.ReLU(inplace=True),
            nn.Conv2d(8 * c, 8 * c, 3, padding=4, dilation=4), nn.BatchNorm2d(8 * c), nn.ReLU(inplace=True),
        )
        self.upconv3, self.dec3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, stride=2), _block(8 * c, 4 * c)
        self.upconv2, self.dec2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2), _block(4 * c, 2 * c)
        self.upconv1, self.dec1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2), _block(2 * c, c)
        self.final = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.upconv3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.upconv2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.upconv1(d2), e1], 1))
        return self.final(d1)


class CGANIRSeparator(nn.Module):
    """Waveform wrapper: (B,C,T) bleeding tracks -> (B,C,T) estimates, each track independently."""

    def __init__(self, config: CGANIRConfig = None):
        super().__init__()
        self.config = config or CGANIRConfig()
        self.generator = UNetGenerator(self.config.base_ch)
        self.register_buffer("window", torch.hann_window(self.config.n_fft, periodic=True), persistent=False)

    def get_config(self):
        return asdict(self.config)

    def stft(self, x):
        c = self.config
        return torch.stft(x, c.n_fft, c.hop, c.n_fft, window=self.window.to(x.dtype), center=True,
                          pad_mode="constant", return_complex=True)

    def magnitude(self, mag):
        """Generator on a (N,F,T) magnitude; pads F and T to multiples of 8 and crops back."""
        f, t = mag.shape[-2:]
        pf, pt = (-f) % 8, (-t) % 8
        z = F.pad(mag[:, None], (0, pt, 0, pf))
        return self.generator(z)[:, 0, :f, :t]

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"Expected (B,C,T), got {tuple(x.shape)}")
        b, ch, n = x.shape
        spec = self.stft(x.reshape(b * ch, n).float())
        mag = self.magnitude(spec.abs()).clamp_min(0.0)
        phase = torch.polar(torch.ones_like(mag), spec.angle())
        c = self.config
        y = torch.istft(mag * phase, c.n_fft, c.hop, c.n_fft, window=self.window.to(mag.dtype),
                        center=True, length=n)
        return y.reshape(b, ch, n).to(x.dtype)
