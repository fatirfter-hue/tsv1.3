"""
This module implements the feature extraction pipeline that runs before training.
It extracts mel spectrograms and variance features (energy, breathiness, voicing,
tension) from raw audio. These features help the model learn cleaner harmonic
structure and reduce the "buzziness" that can appear in trained voices.

The key insight from DiffSinger is that by using a harmonic separator to split
the audio into harmonic and aperiodic components, we can extract more meaningful
variance features that capture the true harmonic structure of the voice.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import librosa
import numpy as np
import torch

from .harmonic_separator import DecomposedWaveform


def get_mel_torch(
        waveform: np.ndarray, samplerate: int,
        *,
        num_mel_bins: int = 128, hop_size: int = 512, win_size: int = 2048,
        fft_size: int = 2048, fmin: float = 40, fmax: float = 16000,
        keyshift: float = 0, speed: float = 1, device: Optional[str] = None
) -> np.ndarray:
    """Compute mel spectrogram from waveform.

    Ported from DiffSinger's binarizer_utils.get_mel_torch().
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    stft = _get_stft(samplerate, num_mel_bins, fft_size, win_size, hop_size, fmin, fmax, device=device)
    with torch.no_grad():
        wav_torch = torch.from_numpy(waveform).to(device)
        mel_torch = stft.get_mel(wav_torch.unsqueeze(0), keyshift=keyshift, speed=speed).squeeze(0).T
        return mel_torch.cpu().numpy()


_STFT_CACHE: dict = {}


def _get_stft(samplerate, num_mel_bins, fft_size, win_size, hop_size, fmin, fmax, device='cpu'):
    """Get or create an STFT instance (cached)."""
    key = (samplerate, num_mel_bins, fft_size, win_size, hop_size, fmin, fmax, device)
    if key not in _STFT_CACHE:
        try:
            from .nsf_hifigan import STFT
        except ImportError:
            raise ImportError(
                "The feature extractor requires the STFT module. "
                "Ensure nsf_hifigan.py is available."
            )
        _STFT_CACHE[key] = STFT(samplerate, num_mel_bins, fft_size, win_size, hop_size, fmin, fmax, device=device)
    return _STFT_CACHE[key]


def get_energy_librosa(
        waveform: np.ndarray, length: int, *,
        hop_size: int, win_size: int, domain: str = 'db'
) -> np.ndarray:
    """Compute RMS energy of the waveform in dB.

    Ported from DiffSinger's binarizer_utils.get_energy_librosa().
    """
    energy = librosa.feature.rms(y=waveform, frame_length=win_size, hop_length=hop_size)[0]
    if len(energy) < length:
        energy = np.pad(energy, (0, length - len(energy)))
    energy = energy[:length]
    if domain == 'db':
        energy = librosa.amplitude_to_db(energy)
    elif domain == 'amplitude':
        pass
    else:
        raise ValueError(f'Invalid domain: {domain}')
    return energy


def get_breathiness(
        waveform: Union[np.ndarray, DecomposedWaveform],
        samplerate: int, f0: np.ndarray, length: int,
        *, hop_size: Optional[int] = None, fft_size: Optional[int] = None,
        win_size: Optional[int] = None, algorithm: str = 'world',
        model_path: Optional[str] = None, device: Optional[str] = None
) -> np.ndarray:
    """Compute breathiness: RMS of the aperiodic part, in dB.

    Ported from DiffSinger's binarizer_utils.get_breathiness().
    """
    if not isinstance(waveform, DecomposedWaveform):
        waveform = DecomposedWaveform(
            waveform=waveform, samplerate=samplerate, f0=f0,
            hop_size=hop_size, fft_size=fft_size, win_size=win_size,
            algorithm=algorithm, model_path=model_path, device=device
        )
    waveform_ap = waveform.aperiodic()
    breathiness = get_energy_librosa(
        waveform_ap, length=length,
        hop_size=waveform.hop_size, win_size=waveform.win_size
    )
    return breathiness


def get_voicing(
        waveform: Union[np.ndarray, DecomposedWaveform],
        samplerate: int, f0: np.ndarray, length: int,
        *, hop_size: Optional[int] = None, fft_size: Optional[int] = None,
        win_size: Optional[int] = None, algorithm: str = 'world',
        model_path: Optional[str] = None, device: Optional[str] = None
) -> np.ndarray:
    """Compute voicing: RMS of the harmonic part, in dB.

    Ported from DiffSinger's binarizer_utils.get_voicing().
    """
    if not isinstance(waveform, DecomposedWaveform):
        waveform = DecomposedWaveform(
            waveform=waveform, samplerate=samplerate, f0=f0,
            hop_size=hop_size, fft_size=fft_size, win_size=win_size,
            algorithm=algorithm, model_path=model_path, device=device
        )
    waveform_sp = waveform.harmonic()
    voicing = get_energy_librosa(
        waveform_sp, length=length,
        hop_size=waveform.hop_size, win_size=waveform.win_size
    )
    return voicing


def get_tension_base_harmonic(
        waveform: Union[np.ndarray, DecomposedWaveform],
        samplerate: int, f0: np.ndarray, length: int,
        *, hop_size: Optional[int] = None, fft_size: Optional[int] = None,
        win_size: Optional[int] = None, algorithm: str = 'world',
        model_path: Optional[str] = None, device: Optional[str] = None,
        domain: str = 'logit'
) -> np.ndarray:
    """Compute tension: ratio of non-base harmonics to full harmonic energy.

    Ported from DiffSinger's binarizer_utils.get_tension_base_harmonic().
    """
    if not isinstance(waveform, DecomposedWaveform):
        waveform = DecomposedWaveform(
            waveform=waveform, samplerate=samplerate, f0=f0,
            hop_size=hop_size, fft_size=fft_size, win_size=win_size,
            algorithm=algorithm, model_path=model_path, device=device
        )
    waveform_h = waveform.harmonic()
    waveform_base_h = waveform.harmonic(0)
    energy_base_h = get_energy_librosa(
        waveform_base_h, length,
        hop_size=waveform.hop_size, win_size=waveform.win_size,
        domain='amplitude'
    )
    energy_h = get_energy_librosa(
        waveform_h, length,
        hop_size=waveform.hop_size, win_size=waveform.win_size,
        domain='amplitude'
    )
    tension = np.sqrt(np.clip(energy_h ** 2 - energy_base_h ** 2, a_min=0, a_max=None)) / (energy_h + 1e-5)
    if domain == 'ratio':
        tension = np.clip(tension, a_min=0, a_max=1)
    elif domain == 'db':
        tension = np.clip(tension, a_min=1e-5, a_max=1)
        tension = librosa.amplitude_to_db(tension)
    elif domain == 'logit':
        tension = np.clip(tension, a_min=1e-4, a_max=1 - 1e-4)
        tension = np.log(tension / (1 - tension))
    return tension


class SinusoidalSmoothingConv1d(torch.nn.Conv1d):
    """Smoothing convolution with a sinusoidal kernel.

    Ported from DiffSinger's binarizer_utils.SinusoidalSmoothingConv1d.
    """

    def __init__(self, kernel_size):
        super().__init__(
            in_channels=1,
            out_channels=1,
            kernel_size=max(kernel_size, 1),
            bias=False,
            padding='same',
            padding_mode='replicate'
        )
        if kernel_size > 1:
            smooth_kernel = torch.sin(torch.from_numpy(
                np.linspace(0, 1, kernel_size).astype(np.float32) * np.pi
            ))
            smooth_kernel /= smooth_kernel.sum()
        else:
            smooth_kernel = torch.tensor([1.0], dtype=torch.float32)
        self.weight.data = smooth_kernel[None, None]


class VocoderFeatureExtractor:
    """
    Extracts vocoder features from audio for training.

    This is the main entry point for feature extraction. It combines the harmonic
    separator with the vocoder feature extraction pipeline to produce a rich set
    of features that help the model learn cleaner harmonic structure.

    Parameters
    ----------
    sample_rate : int
        Audio sample rate (default: 48000 for TrainSV).
    hop_size : int
        Hop size in samples.
    win_size : int
        Window size in samples.
    fft_size : int
        FFT size in samples.
    num_mel_bins : int
        Number of mel bins.
    fmin : float
        Minimum frequency for mel filterbank.
    fmax : float
        Maximum frequency for mel filterbank.
    hnsep_algorithm : str
        Harmonic separator algorithm: 'world' or 'vr'.
    hnsep_model_path : str, optional
        Path to VR model checkpoint (required if algorithm='vr').
    use_energy : bool
        Whether to extract energy features.
    use_breathiness : bool
        Whether to extract breathiness features.
    use_voicing : bool
        Whether to extract voicing features.
    use_tension : bool
        Whether to extract tension features.
    energy_smooth_width : float
        Smoothing width for energy in seconds.
    breathiness_smooth_width : float
        Smoothing width for breathiness in seconds.
    voicing_smooth_width : float
        Smoothing width for voicing in seconds.
    tension_smooth_width : float
        Smoothing width for tension in seconds.
    device : str, optional
        Computation device.
    """

    def __init__(
            self,
            sample_rate: int = 48000,
            hop_size: int = 240,
            win_size: int = 960,
            fft_size: int = 960,
            num_mel_bins: int = 128,
            fmin: float = 40,
            fmax: float = 16000,
            hnsep_algorithm: str = 'vr',
            hnsep_model_path: Optional[str] = None,
            use_energy: bool = True,
            use_breathiness: bool = True,
            use_voicing: bool = True,
            use_tension: bool = True,
            energy_smooth_width: float = 0.06,
            breathiness_smooth_width: float = 0.06,
            voicing_smooth_width: float = 0.06,
            tension_smooth_width: float = 0.06,
            device: Optional[str] = None
    ):
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        self.win_size = win_size
        self.fft_size = fft_size
        self.num_mel_bins = num_mel_bins
        self.fmin = fmin
        self.fmax = fmax
        self.hnsep_algorithm = hnsep_algorithm
        self.hnsep_model_path = hnsep_model_path
        self.use_energy = use_energy
        self.use_breathiness = use_breathiness
        self.use_voicing = use_voicing
        self.use_tension = use_tension
        self.energy_smooth_width = energy_smooth_width
        self.breathiness_smooth_width = breathiness_smooth_width
        self.voicing_smooth_width = voicing_smooth_width
        self.tension_smooth_width = tension_smooth_width
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self._timestep = hop_size / sample_rate

        # Smoothing convs (lazily initialized)
        self._energy_smooth = None
        self._breathiness_smooth = None
        self._voicing_smooth = None
        self._tension_smooth = None

    def extract_features(
            self, waveform: np.ndarray, f0: np.ndarray
    ) -> dict:
        """Extract all features from a waveform and its F0 contour.

        Parameters
        ----------
        waveform : np.ndarray
            Audio waveform, shape [T].
        f0 : np.ndarray
            F0 contour, shape [n_frames].

        Returns
        -------
        dict with keys:
            - mel: np.ndarray [n_frames, num_mel_bins]
            - energy: np.ndarray [n_frames] (if use_energy)
            - breathiness: np.ndarray [n_frames] (if use_breathiness)
            - voicing: np.ndarray [n_frames] (if use_voicing)
            - tension: np.ndarray [n_frames] (if use_tension)
        """
        mel = get_mel_torch(
            waveform, self.sample_rate,
            num_mel_bins=self.num_mel_bins, hop_size=self.hop_size,
            win_size=self.win_size, fft_size=self.fft_size,
            fmin=self.fmin, fmax=self.fmax, device=self.device
        )
        length = mel.shape[0]
        features = {'mel': mel}

        if self.use_energy:
            energy = get_energy_librosa(
                waveform, length, hop_size=self.hop_size, win_size=self.win_size
            ).astype(np.float32)
            if self._energy_smooth is None:
                self._energy_smooth = SinusoidalSmoothingConv1d(
                    round(self.energy_smooth_width / self._timestep)
                ).eval().to(self.device)
            energy = self._energy_smooth(
                torch.from_numpy(energy).to(self.device)[None]
            )[0]
            features['energy'] = energy.cpu().numpy()

        # Create decomposed waveform for variance features
        if self.use_breathiness or self.use_voicing or self.use_tension:
            dec_waveform = DecomposedWaveform(
                waveform, samplerate=self.sample_rate, f0=f0,
                hop_size=self.hop_size, fft_size=self.fft_size,
                win_size=self.win_size, algorithm=self.hnsep_algorithm,
                model_path=self.hnsep_model_path, device=self.device
            )

            if self.use_breathiness:
                breathiness = get_breathiness(
                    dec_waveform, None, None, length=length
                )
                if self._breathiness_smooth is None:
                    self._breathiness_smooth = SinusoidalSmoothingConv1d(
                        round(self.breathiness_smooth_width / self._timestep)
                    ).eval().to(self.device)
                breathiness = self._breathiness_smooth(
                    torch.from_numpy(breathiness).to(self.device)[None]
                )[0]
                features['breathiness'] = breathiness.cpu().numpy()

            if self.use_voicing:
                voicing = get_voicing(
                    dec_waveform, None, None, length=length
                )
                if self._voicing_smooth is None:
                    self._voicing_smooth = SinusoidalSmoothingConv1d(
                        round(self.voicing_smooth_width / self._timestep)
                    ).eval().to(self.device)
                voicing = self._voicing_smooth(
                    torch.from_numpy(voicing).to(self.device)[None]
                )[0]
                features['voicing'] = voicing.cpu().numpy()

            if self.use_tension:
                tension = get_tension_base_harmonic(
                    dec_waveform, None, None, length=length, domain='logit'
                )
                if self._tension_smooth is None:
                    self._tension_smooth = SinusoidalSmoothingConv1d(
                        round(self.tension_smooth_width / self._timestep)
                    ).eval().to(self.device)
                tension = self._tension_smooth(
                    torch.from_numpy(tension).to(self.device)[None]
                )[0]
                features['tension'] = tension.cpu().numpy()

        return features
