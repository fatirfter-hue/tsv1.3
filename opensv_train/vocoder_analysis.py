"""Capture legal Flat vocoder frames before supervising acoustic predictions."""
from __future__ import annotations

import math
import numpy as np
import torch

from .capture_loss import CaptureObjective


def phrase_target_key(phrase):
    """Different phrases/speakers from one recording must not share a target."""
    return (phrase.utterance.speaker, phrase.utterance.name,
            round(phrase.start*48000), phrase.frames, phrase.transpose)


def extract_target_frames(vocoder, target_audio, f0, voiced, timing,
                          initial_frames=None, iterations=150, lr=.01, device='cuda'):
    """Fit fixed-pitch/voicing, bounded features with audible-level supervision.

    The target has an independent oscillator phase, so waveform MSE is not a
    valid capture objective. timing is kept for API compatibility; the vocoder
    computes its native timing from the fixed F0.
    """
    f0 = np.asarray(f0, np.float32)
    voiced = np.asarray(voiced, bool)
    if len(f0) != len(voiced) or np.any(f0 <= 0):
        raise ValueError('Capture needs positive F0 and one voicing value per frame')
    target = torch.as_tensor(target_audio, dtype=torch.float32, device=device).detach()
    if target.numel() != len(f0)*vocoder.hop:
        raise ValueError('Capture audio must have exactly frames * hop samples')
    normalizer = vocoder.input_normalizer
    fixed_f0 = torch.from_numpy(f0).to(device)
    fixed_voicing = torch.from_numpy(voiced).to(device).float()
    if initial_frames is None:
        packed = target.new_full((len(f0),72),(normalizer.target_lower+normalizer.target_upper)*.5)
        initial_frames = normalizer.denormalize(packed)
    seed = initial_frames.detach().to(device).clone()
    if seed.shape != (len(f0),72):
        raise ValueError('Initial capture frames must match the phrase')
    seed[:,0], seed[:,1] = fixed_voicing, fixed_f0
    normalized = vocoder.normalize(seed).detach()
    features = torch.nn.Parameter(normalized[:,2:].clone())
    initial = features.detach().clone()
    objective = CaptureObjective(target,fixed_f0,fixed_voicing.bool(),vocoder.hop,vocoder.sample_rate)
    optimizer = torch.optim.Adam([features],lr=lr)

    def decode():
        packed = torch.cat([normalized[:,:2],features.clamp(normalizer.target_lower,normalizer.target_upper)],dim=1)
        values = normalizer.denormalize(packed)
        return torch.cat([fixed_voicing[:,None],fixed_f0[:,None],values[:,2:3].clamp(.01,3.),
                          values[:,3:67],values[:,67:].clamp(0,1)],dim=1)

    best_score, best = math.inf, seed
    for step in range(iterations+1):
        optimizer.zero_grad(set_to_none=True)
        frames = decode()
        terms = objective(vocoder(frames,deterministic_noise=True).samples)
        anchor = (features-initial).square().mean()
        smooth = (features.diff(dim=0)-initial.diff(dim=0)).square().mean() if len(f0)>1 else anchor*0
        loss = terms['total']+.01*anchor+.01*smooth
        score = float(loss.detach())
        if not math.isfinite(score):
            raise FloatingPointError('Nonfinite capture objective')
        if score < best_score:
            best_score, best = score, frames.detach().clone()
        if step%25==0 or step==iterations:
            print(f'capture {step}/{iterations}: total={score:.5f} harmonic={float(terms["harmonic_noise"].detach()):.5f}',flush=True)
        if step==iterations:
            break
        # Only feature gradients: do not accumulate gradients on model weights.
        (features.grad,) = torch.autograd.grad(loss,features)
        torch.nn.utils.clip_grad_norm_([features],10.,error_if_nonfinite=True)
        optimizer.step()
        for group in optimizer.param_groups:
            group['lr']=lr*(.2+.8*.5*(1+math.cos(math.pi*step/max(iterations,1))))
    return best


def extract_target_frames_batch(vocoder, phrases, acoustic_model=None, device='cuda',iterations=150,lr=.01):
    targets={}
    for phrase in phrases:
        hz,voiced=phrase.frame_f0()
        initial=None
        if acoustic_model is not None:
            with torch.no_grad():
                initial=acoustic_model(phrase.timed_phonemes(),torch.from_numpy(np.log(hz).astype(np.float32)).to(device),seed=5489).frames
        targets[phrase_target_key(phrase)]=extract_target_frames(
            vocoder,torch.from_numpy(phrase.audio()).to(device),hz,voiced,vocoder._timing(hz.astype(np.float32)),
            initial_frames=initial,iterations=iterations,lr=lr,device=device).cpu()
    return targets
