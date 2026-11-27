"""
Splits a waveform into harmonic (pitched/voiced) and aperiodic (noise/unvoiced)
components. Two algorithms are supported:

  - ``world``: PyWorld signal processing (cheaptrick + d4c). Fast, no model needed.
  - ``vr``:    Vocal Remover neural network (CascadedNet). Higher quality but
               requires the model checkpoint and a GPU for reasonable speed.

The harmonic separator is used during feature extraction to compute:
  - breathiness: RMS of the aperiodic part
  - voicing:     RMS of the harmonic part
  - tension:     ratio of non-base harmonics to full harmonic energy

These variance features help the model learn cleaner harmonic structure and
reduce the "buzziness" that can appear in trained voices.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch.nn import functional as F


class DecomposedWaveform:
    """Factory that dispatches to the chosen separator implementation."""

    def __new__(
        cls, waveform, samplerate, f0,
        *,
        hop_size=None, fft_size=None, win_size=None,
        algorithm='world', device=None, model_path=None
    ):
        if algorithm == 'world':
            obj = object.__new__(DecomposedWaveformPyWorld)
            obj._init(
                waveform=waveform, samplerate=samplerate, f0=f0,
                hop_size=hop_size, fft_size=fft_size, win_size=win_size,
                device=device
            )
        elif algorithm == 'vr':
            obj = object.__new__(DecomposedWaveformVocalRemover)
            obj._init(
                waveform=waveform, samplerate=samplerate, f0=f0, hop_size=hop_size,
                fft_size=fft_size, win_size=win_size, model_path=model_path,
                device=device
            )
        else:
            raise ValueError(f"Unknown harmonic separator algorithm: {algorithm!r}. "
                             f"Choose 'world' or 'vr'.")
        return obj

    @property
    def samplerate(self):
        raise NotImplementedError()

    @property
    def hop_size(self):
        raise NotImplementedError()

    @property
    def fft_size(self):
        raise NotImplementedError()

    @property
    def win_size(self):
        raise NotImplementedError()

    def harmonic(self, k: int = None) -> np.ndarray:
        raise NotImplementedError()

    def aperiodic(self) -> np.ndarray:
        raise NotImplementedError()


class DecomposedWaveformPyWorld(DecomposedWaveform):
    """PyWorld-based harmonic/aperiodic separation using cheaptrick + d4c."""

    def _init(
            self, waveform, samplerate, f0,
            *,
            hop_size=None, fft_size=None, win_size=None, base_harmonic_radius=3.5,
            device=None
    ):
        try:
            import pyworld as pw
        except ImportError:
            raise ImportError(
                "The 'world' harmonic separator requires pyworld. "
                "Install it with: pip install pyworld"
            )
        self._pw = pw
        self._waveform = waveform
        self._samplerate = samplerate
        self._f0 = f0
        self._hop_size = hop_size
        self._fft_size = fft_size if fft_size is not None else win_size
        self._win_size = win_size if win_size is not None else fft_size
        self._time_step = hop_size / samplerate
        self._half_width = base_harmonic_radius
        self._device = ('cuda' if torch.cuda.is_available() else 'cpu') if device is None else device
        self._f0_world = None
        self._sp = None
        self._ap = None
        self._harmonic_part: Optional[np.ndarray] = None
        self._aperiodic_part: Optional[np.ndarray] = None
        self._harmonics: Dict[int, np.ndarray] = {}

    @property
    def samplerate(self):
        return self._samplerate

    @property
    def hop_size(self):
        return self._hop_size

    @property
    def fft_size(self):
        return self._fft_size

    @property
    def win_size(self):
        return self._win_size

    def _world_extraction(self):
        pw = self._pw
        # Add tiny noise to avoid NaN from D4C in rare edge cases
        x = self._waveform.astype(np.double) + np.random.randn(*self._waveform.shape) * 1e-5
        samplerate = self._samplerate
        f0 = self._f0.astype(np.double)

        hop_size = self._hop_size
        fft_size = self._fft_size

        wav_frames = (x.shape[0] + hop_size - 1) // hop_size
        f0_frames = f0.shape[0]
        if f0_frames < wav_frames:
            f0 = np.pad(f0, (0, wav_frames - f0_frames), mode='constant', constant_values=(f0[0], f0[-1]))
        elif f0_frames > wav_frames:
            f0 = f0[:wav_frames]

        time_step = hop_size / samplerate
        t = np.arange(0, wav_frames) * time_step
        self._f0_world = f0
        self._sp = pw.cheaptrick(x, f0, t, samplerate, fft_size=fft_size)
        self._ap = pw.d4c(x, f0, t, samplerate, fft_size=fft_size)

    def _kth_harmonic(self, k: int) -> np.ndarray:
        """Extract the Kth harmonic (0-indexed) via STFT masking."""
        if k in self._harmonics:
            return self._harmonics[k]

        from .interp_f0 import interp_f0

        hop_size = self._hop_size
        win_size = self._win_size
        samplerate = self._samplerate
        half_width = self._half_width
        device = self._device

        waveform = torch.from_numpy(self.harmonic()).unsqueeze(0).to(device)
        n_samples = waveform.shape[1]
        f0 = self._f0 * (k + 1)
        pad_size = int(n_samples // hop_size) - len(f0) + 1
        if pad_size > 0:
            f0 = np.pad(f0, (0, pad_size), mode='constant', constant_values=(f0[0], f0[-1]))

        f0, _ = interp_f0(f0, uv=f0 == 0)
        f0 = torch.from_numpy(f0).to(device)[None, :, None]
        n_f0_frames = f0.shape[1]

        phase = torch.arange(win_size, dtype=waveform.dtype, device=device) / win_size * 2 * np.pi
        nuttall_window = (
                0.355768
                - 0.487396 * torch.cos(phase)
                + 0.144232 * torch.cos(2 * phase)
                - 0.012604 * torch.cos(3 * phase)
        )
        spec = torch.stft(
            waveform,
            n_fft=win_size,
            win_length=win_size,
            hop_length=hop_size,
            window=nuttall_window,
            center=True,
            return_complex=True
        ).permute(0, 2, 1)
        n_spec_frames, n_specs = spec.shape[1:]
        idx = torch.arange(n_specs).unsqueeze(0).unsqueeze(0).to(f0)
        center = f0 * win_size / samplerate
        start = torch.clip(center - half_width, min=0)
        end = torch.clip(center + half_width, max=n_specs)
        idx_mask = (center >= 1) & (idx >= start) & (idx < end)
        if n_f0_frames < n_spec_frames:
            idx_mask = F.pad(idx_mask, [0, 0, 0, n_spec_frames - n_f0_frames])
        spec = spec * idx_mask[:, :n_spec_frames, :]
        self._harmonics[k] = torch.istft(
            spec.permute(0, 2, 1),
            n_fft=win_size,
            win_length=win_size,
            hop_length=hop_size,
            window=nuttall_window,
            center=True,
            length=n_samples
        ).squeeze(0).cpu().numpy()

        return self._harmonics[k]

    def harmonic(self, k: int = None) -> np.ndarray:
        if k is not None:
            return self._kth_harmonic(k)
        if self._harmonic_part is not None:
            return self._harmonic_part
        if self._sp is None or self._ap is None:
            self._world_extraction()
        self._harmonic_part = self._pw.synthesize(
            self._f0_world,
            np.clip(self._sp * (1 - self._ap * self._ap), a_min=1e-16, a_max=None),
            np.zeros_like(self._ap),
            self._samplerate, frame_period=self._time_step * 1000
        ).astype(np.float32)
        return self._harmonic_part

    def aperiodic(self) -> np.ndarray:
        if self._aperiodic_part is not None:
            return self._aperiodic_part
        if self._sp is None or self._ap is None:
            self._world_extraction()
        self._aperiodic_part = self._pw.synthesize(
            self._f0_world, self._sp * self._ap * self._ap, np.ones_like(self._ap),
            self._samplerate, frame_period=self._time_step * 1000
        ).astype(np.float32)
        return self._aperiodic_part


# ---------------------------------------------------------------------------
# Vocal Remover (VR) neural separator
# ---------------------------------------------------------------------------

_SEP_MODEL = None


def _load_vr_model(model_path, device='cpu'):
    """Load the CascadedNet-based vocal separator model."""
    try:
        from .vr_separator import CascadedNet
    except ImportError:
        raise ImportError(
            "The 'vr' harmonic separator requires the VR model files. "
            "Ensure the vr_separator module is available."
        )
    import pathlib
    import yaml

    model_path = pathlib.Path(model_path)
    config_file = model_path.with_name('config.yaml')
    with open(config_file, "r") as config:
        args = yaml.safe_load(config)

    class DotDict(dict):
        def __getattr__(*args):
            val = dict.get(*args)
            return DotDict(val) if type(val) is dict else val
        __setattr__ = dict.__setitem__
        __delattr__ = dict.__delitem__

    args = DotDict(args)
    model = CascadedNet(
        args.n_fft,
        args.hop_length,
        args.n_out,
        args.n_out_lstm,
        True,
        is_mono=args.is_mono
    )
    model.to(device)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model


class DecomposedWaveformVocalRemover(DecomposedWaveformPyWorld):
    """Neural vocal remover that separates harmonic and aperiodic components."""

    def _init(
            self, waveform, samplerate, f0,
            hop_size=None, fft_size=None, win_size=None, base_harmonic_radius=3.5,
            model_path=None, device=None
    ):
        super()._init(
            waveform, samplerate, f0, hop_size=hop_size, fft_size=fft_size,
            win_size=win_size, base_harmonic_radius=base_harmonic_radius, device=device
        )
        global _SEP_MODEL
        if _SEP_MODEL is None:
            if model_path is None:
                raise ValueError("VR separator requires model_path to the checkpoint")
            _SEP_MODEL = _load_vr_model(model_path, self._device)
        self.sep_model = _SEP_MODEL

    def _infer(self):
        with torch.no_grad():
            x = torch.from_numpy(self._waveform).to(self._device).reshape(1, 1, -1)
            if not self.sep_model.is_mono:
                x = x.repeat(1, 2, 1)
            x = self.sep_model.predict_from_audio(x)
            x = torch.mean(x, dim=1)
            self._harmonic_part = x.squeeze().cpu().numpy()
            self._aperiodic_part = self._waveform - self._harmonic_part

    def harmonic(self, k: int = None) -> np.ndarray:
        if k is not None:
            return self._kth_harmonic(k)
        if self._harmonic_part is not None:
            return self._harmonic_part
        self._infer()
        return self._harmonic_part

    def aperiodic(self) -> np.ndarray:
        if self._aperiodic_part is not None:
            return self._aperiodic_part
        self._infer()
        return self._aperiodic_part
