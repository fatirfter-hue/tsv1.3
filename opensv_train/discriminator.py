"""Training-only spectral patch critics, preserving frequency and time detail."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


class Discriminator(nn.Module):
    def __init__(self, sample_rate=48000, hop=240):
        super().__init__()
        self.sample_rate, self.hop = sample_rate, hop
        self.scales = (512, 1024, 2048)
        self.periods = (2,3,5,7,11)
        self.convs = nn.ModuleList()
        self.period_convs = nn.ModuleList()
        for size in self.scales:
            self.register_buffer(f'window{size}', torch.hann_window(size))
            layers=[]
            for before,after in ((1,16),(16,32),(32,64)):
                layers.extend([nn.Conv2d(before,after,(3,5),stride=(2,2),padding=(1,2)),nn.LeakyReLU(.2)])
            layers.append(nn.Conv2d(64,1,3,padding=1))
            self.convs.append(nn.ModuleList(layers))
        for period in self.periods:
            layers=[]
            for before,after in ((1,8),(8,16),(16,32),(32,64)):
                layers.extend([nn.Conv2d(before,after,(5,1),stride=(3,1),padding=(2,0)),nn.LeakyReLU(.2)])
            layers.append(nn.Conv2d(64,1,(3,1),padding=(1,0)))
            self.period_convs.append(nn.Sequential(*layers))

    def forward(self, audio, *, features=False):
        if audio.ndim == 1:audio=audio[None]
        normalized=audio/(audio.square().mean(-1,keepdim=True)+1e-8).sqrt()
        scores=[];maps=[]
        for size,layers in zip(self.scales,self.convs):
            magnitude=torch.stft(normalized,size,self.hop//4,window=getattr(self,f'window{size}'),
                                 return_complex=True,pad_mode='constant').abs()
            x=torch.log1p(magnitude/(size**.5)*10)[:,None]
            for layer in layers:
                x=layer(x)
                if isinstance(layer,nn.LeakyReLU):maps.append(x)
            scores.append(F.adaptive_avg_pool1d(x.flatten(1)[:,None],128).squeeze(1))
        for period,layers in zip(self.periods,self.period_convs):
            padding=(-normalized.shape[-1])%period
            x=F.pad(normalized,(0,padding)).reshape(normalized.shape[0],1,-1,period)
            logits=layers(x).flatten(1)
            scores.append(F.adaptive_avg_pool1d(logits[:,None],128).squeeze(1))
        logits=torch.cat(scores,dim=1)
        return (logits,maps) if features else logits


def discriminator_loss(discriminator,real,fake):
    real_logits=discriminator(real);fake_logits=discriminator(fake.detach())
    return F.binary_cross_entropy_with_logits(real_logits,torch.ones_like(real_logits))+F.binary_cross_entropy_with_logits(fake_logits,torch.zeros_like(fake_logits))


def generator_adversarial_loss(discriminator,fake,real=None):
    states=[p.requires_grad for p in discriminator.parameters()]
    for p in discriminator.parameters():p.requires_grad_(False)
    try:
        logits,fake_maps=discriminator(fake,features=True)
        loss=F.binary_cross_entropy_with_logits(logits,torch.ones_like(logits))
        if real is not None:
            with torch.no_grad():_,real_maps=discriminator(real,features=True)
            loss=loss+sum(F.l1_loss(a,b.detach()) for a,b in zip(fake_maps,real_maps))/len(fake_maps)
        return loss
    finally:
        for p,state in zip(discriminator.parameters(),states):p.requires_grad_(state)
