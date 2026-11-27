from __future__ import annotations

import functools
import math

import numpy as np
import torch
import torch.nn.functional as F

from .losses import mel_filterbank

N_FFT = 1024
HOP = 240
MELS = 80
CEPSTRA = 24
FLOOR_DB = 60.0
ACTIVE_DB = 50.0
DB = 10.0 / math.log(10.0)
GROUPS = {
    "vowel": ("vowel", "diphthong"),
    "sonorant": ("nasal", "liquid", "semivowel"),
    "obstruent": ("stop", "affricate", "fricative", "aspirate"),
    "silence": ("silence", "breath"),
}


def group_of(category: str) -> str | None:
    return next((group for group, categories in GROUPS.items() if category in categories), None)


@functools.cache
def _matrices(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mel = torch.from_numpy(mel_filterbank(48000, N_FFT, MELS, 40.0, 16000.0))
    k, n = np.arange(1, CEPSTRA + 1)[:, None], np.arange(MELS)[None, :]
    dct = torch.from_numpy((np.cos(np.pi * k * (n + 0.5) / MELS) * math.sqrt(2.0 / MELS)).astype(np.float32))
    return mel.to(device, dtype), dct.to(device, dtype), torch.hann_window(N_FFT, device=device, dtype=dtype)


def _mel_power(signal: torch.Tensor) -> torch.Tensor:
    mel, _, window = _matrices(signal.device, signal.dtype)
    power = torch.stft(F.pad(signal, (HOP // 2, 0)), N_FFT, HOP, window=window, return_complex=True).abs().pow(2)
    return mel @ power[:, 1:len(signal) // HOP + 1]


def _frame_db(signal: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.log10(signal[:len(signal) // HOP * HOP].reshape(-1, HOP).pow(2).mean(dim=1) + 1e-12)


def _mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return values[mask].mean() if mask.any() else values.new_full((), float("nan"))


def acoustic_metrics(predicted: torch.Tensor, target: torch.Tensor, groups: np.ndarray) -> dict[str, torch.Tensor]:
    # One value per 5 ms frame; `groups` names each frame's phone group. Frames of a silent target
    # are only scored in the silence group, so the noise floor does not dominate the others.
    predicted_mel, target_mel = _mel_power(predicted), _mel_power(target)
    floor = target_mel.max() * 10.0 ** (-FLOOR_DB / 10.0)
    predicted_log, target_log = torch.log(predicted_mel + floor), torch.log(target_mel + floor)
    _, dct, _ = _matrices(predicted.device, predicted.dtype)
    difference = dct @ (0.5 * (predicted_log - target_log))
    cepstral = DB * math.sqrt(2.0) * difference.pow(2).sum(dim=0).sqrt()
    spectral = (DB * (predicted_log - target_log).abs()).mean(dim=0)
    predicted_db, target_db = _frame_db(predicted), _frame_db(target)
    frames = len(cepstral)
    names = groups[:frames]
    active = target_db[:frames] > target_db.max() - ACTIVE_DB
    masks = {group: torch.from_numpy(names == group).to(predicted.device) for group in GROUPS}
    terms = {"mcd": _mean(cepstral, active)}
    for group, mask in masks.items():
        scored = mask if group == "silence" else mask & active
        terms[f"mcd_{group}"] = _mean(cepstral, scored)
        terms[f"mel_db_{group}"] = _mean(spectral, scored)
    steps = active[1:] & active[:-1]
    predicted_flux = (predicted_log[:, 1:] - predicted_log[:, :-1]).abs().mean(dim=0)
    target_flux = (target_log[:, 1:] - target_log[:, :-1]).abs().mean(dim=0)
    terms["flux_ratio"] = _mean(predicted_flux, steps) / _mean(target_flux, steps)
    obstruent = steps & masks["obstruent"][1:]
    terms["flux_ratio_obstruent"] = _mean(predicted_flux, obstruent) / _mean(target_flux, obstruent)
    gap = predicted_db[:frames] - target_db[:frames]
    terms["energy_error"] = _mean(gap.abs(), active)
    terms["level_bias"] = _mean(gap, active)
    terms["silence_bias"] = _mean(gap, masks["silence"])
    return terms
