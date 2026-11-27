"""Training-only spectral-detail feedback; no changes to Flat inference."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


class FeatureDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(64))
        self.register_buffer('scale', torch.ones(64))
        layers = []
        for before, after, stride in ((66, 96, 1), (96, 128, 2), (128, 128, 2), (128, 128, 2)):
            layers.extend((spectral_norm(nn.Conv1d(before, after, 5, stride=stride, padding=2)), nn.LeakyReLU(.2)))
        self.layers = nn.ModuleList(layers)
        self.score = spectral_norm(nn.Conv1d(128, 1, 3, padding=1))

    def forward(self, spectrum, condition, *, features=False):
        if spectrum.ndim == 2:
            spectrum, condition = spectrum[None], condition[None]
        value = torch.cat(((spectrum-self.mean)/self.scale, condition), -1).transpose(1, 2)
        maps = []
        for layer in self.layers:
            value = layer(value)
            if isinstance(layer, nn.LeakyReLU):
                maps.append(value)
        logits = self.score(value)
        return (logits, maps) if features else logits


def crop_pair(real, fake, condition, rng, length=64):
    if not len(real) or real.shape != fake.shape or len(condition) != len(real):
        raise ValueError('Spectral feedback needs aligned nonempty feature sequences')
    start = rng.randrange(max(1, len(real)-length+1))
    values = [x[start:start+length] for x in (real, fake, condition)]
    return tuple(F.pad(x.T, (0, length-len(x)), mode='replicate').T if len(x) < length else x for x in values)


def discriminator_loss(critic, real, fake, condition):
    return F.relu(1-critic(real, condition)).mean() + F.relu(1+critic(fake.detach(), condition)).mean()


def generator_feedback(critic, real, fake, condition):
    states = [p.requires_grad for p in critic.parameters()]
    training = critic.training
    for parameter in critic.parameters():
        parameter.requires_grad_(False)
    critic.eval()  # Also freezes spectral-normalization power-iteration buffers.
    try:
        logits, maps = critic(fake, condition, features=True)
        with torch.no_grad():
            _, reference = critic(real, condition, features=True)
        matching = sum(F.l1_loss(a, b) for a, b in zip(maps, reference))/len(maps)
        return -logits.mean(), matching
    finally:
        for parameter, state in zip(critic.parameters(), states):
            parameter.requires_grad_(state)
        critic.train(training)
