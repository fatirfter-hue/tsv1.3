from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn

WEIGHTS = Path(__file__).resolve().parents[1] / "rmvpe" / "rmvpe.pt"
WEIGHTS_URL = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt"
RATE = 16000
HOP = 160
MELS = 128
SEGMENT_FRAMES = 32 * 128
CONTEXT_FRAMES = 32 * 4
THRESHOLD = 0.03
CENTS = 20 * np.arange(360) + 1997.3794084376191


def mel_filters(rate: int = RATE, n_fft: int = 1024, mels: int = MELS, low: float = 30.0, high: float = RATE / 2) -> np.ndarray:
    def to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    edges = 700.0 * (10 ** (np.linspace(to_mel(low), to_mel(high), mels + 2) / 2595.0) - 1.0)
    bins = np.linspace(0, rate / 2, n_fft // 2 + 1)
    ramps = edges[:, None] - bins[None, :]
    widths = np.diff(edges)
    weights = np.maximum(0, np.minimum(-ramps[:-2] / widths[:-1, None], ramps[2:] / widths[1:, None]))
    return (weights * (2.0 / (edges[2:] - edges[:-2]))[:, None]).astype(np.float32)


class ConvBlockRes(nn.Module):
    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(),
        )
        self.shortcut = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else None

    def forward(self, x):
        return self.conv(x) + (x if self.shortcut is None else self.shortcut(x))


class ResEncoderBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int, pool: bool, blocks: int = 4):
        super().__init__()
        self.conv = nn.ModuleList([ConvBlockRes(inputs, outputs)] + [ConvBlockRes(outputs, outputs) for _ in range(blocks - 1)])
        self.pool = nn.AvgPool2d(2) if pool else None

    def forward(self, x):
        for block in self.conv:
            x = block(x)
        return x if self.pool is None else (x, self.pool(x))


class ResDecoderBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int, blocks: int = 4):
        super().__init__()
        self.conv1 = nn.Sequential(nn.ConvTranspose2d(inputs, outputs, 3, 2, 1, output_padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU())
        self.conv2 = nn.ModuleList([ConvBlockRes(outputs * 2, outputs)] + [ConvBlockRes(outputs, outputs) for _ in range(blocks - 1)])

    def forward(self, x, skip):
        x = torch.cat((self.conv1(x), skip), dim=1)
        for block in self.conv2:
            x = block(x)
        return x


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(1)
        self.layers = nn.ModuleList(ResEncoderBlock(1 if i == 0 else 16 << (i - 1), 16 << i, True) for i in range(5))

    def forward(self, x):
        skips = []
        x = self.bn(x)
        for layer in self.layers:
            skip, x = layer(x)
            skips.append(skip)
        return x, skips


class Intermediate(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(ResEncoderBlock(256 if i == 0 else 512, 512, False) for i in range(4))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(ResDecoderBlock(512 >> i, 256 >> i) for i in range(5))

    def forward(self, x, skips):
        for layer, skip in zip(self.layers, reversed(skips)):
            x = layer(x, skip)
        return x


class DeepUnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.intermediate = Intermediate()
        self.decoder = Decoder()

    def forward(self, x):
        x, skips = self.encoder(x)
        return self.decoder(self.intermediate(x), skips)


class BiGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3 * MELS, 256, batch_first=True, bidirectional=True)

    def forward(self, x):
        return self.gru(x)[0]


class Rmvpe(nn.Module):
    def __init__(self):
        super().__init__()
        self.unet = DeepUnet()
        self.cnn = nn.Conv2d(16, 3, 3, padding=1)
        self.fc = nn.Sequential(BiGRU(), nn.Linear(512, 360), nn.Dropout(0.25), nn.Sigmoid())
        self.register_buffer("mel_basis", torch.from_numpy(mel_filters()), persistent=False)
        self.register_buffer("window", torch.hann_window(1024), persistent=False)

    def log_mel(self, audio: torch.Tensor) -> torch.Tensor:
        spectrum = torch.stft(audio, 1024, HOP, window=self.window, center=True, return_complex=True).abs()
        return torch.log(torch.clamp(self.mel_basis @ spectrum, min=1e-5))

    def salience(self, mel: torch.Tensor) -> torch.Tensor:
        frames = mel.shape[-1]
        mel = nn.functional.pad(mel, (0, -frames % 32))
        x = self.cnn(self.unet(mel.T[None, None])).transpose(1, 2).flatten(-2)
        return self.fc(x)[0, :frames]


_model: Rmvpe | None = None


def _load(device: torch.device) -> Rmvpe:
    global _model
    if _model is None:
        if not WEIGHTS.exists():
            WEIGHTS.parent.mkdir(exist_ok=True)
            torch.hub.download_url_to_file(WEIGHTS_URL, str(WEIGHTS))
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        _model = Rmvpe().eval()
        _model.load_state_dict(state.get("model", state))
    return _model.to(device)


def _decode(salience: np.ndarray) -> np.ndarray:
    bins = salience.argmax(axis=1)[:, None] + np.arange(-4, 5)[None, :]
    window = np.clip(bins, 0, 359)
    weights = np.take_along_axis(salience, window, axis=1) * ((bins >= 0) & (bins < 360))
    cents = (weights * CENTS[window]).sum(axis=1) / weights.sum(axis=1)
    return np.where(salience.max(axis=1) > THRESHOLD, 10.0 * 2 ** (cents / 1200.0), 0.0)


@torch.no_grad()
def extract_f0(audio: np.ndarray, rate: int, floor: float, ceiling: float) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = _load(device)
    mel = model.log_mel(torch.from_numpy(resample_poly(audio, RATE, rate).astype(np.float32)).to(device))
    frames = mel.shape[-1]
    parts = []
    for start in range(0, frames, SEGMENT_FRAMES):
        left = max(start - CONTEXT_FRAMES, 0)
        right = min(start + SEGMENT_FRAMES + CONTEXT_FRAMES, frames)
        salience = model.salience(mel[:, left:right])
        parts.append(salience[start - left:start - left + min(SEGMENT_FRAMES, frames - start)].cpu().numpy())
    f0 = _decode(np.concatenate(parts))
    f0[(f0 < floor) | (f0 > ceiling)] = 0.0
    return np.arange(frames) * (HOP / RATE), f0
