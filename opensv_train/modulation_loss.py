"""Match band-envelope pulsing at the recording's actual fundamental frequency."""
from __future__ import annotations
import math
import torch
from torch import nn
from .harmonicity import envelope_modulation
from .capture_loss import CaptureObjective


class EnvelopeModulationLoss(nn.Module):
    def __init__(self, target, f0, voiced, hop=240, sample_rate=48000):
        super().__init__()
        self.hop,self.sample_rate=hop,sample_rate
        self.register_buffer('f0',torch.as_tensor(f0,device=target.device,dtype=target.dtype))
        self.register_buffer('voiced',torch.as_tensor(voiced,device=target.device,dtype=torch.bool))
        with torch.no_grad():
            reference=envelope_modulation(target,self.f0,self.voiced,hop,sample_rate)
        valid=torch.isfinite(reference)&(reference>.02)
        self.register_buffer('reference',reference[valid])
        self.register_buffer('valid',valid)

    def forward(self,wave):
        if not self.valid.any():return wave.sum()*0
        prediction=envelope_modulation(wave,self.f0,self.voiced,self.hop,self.sample_rate)[self.valid]
        return (torch.log(prediction.clamp_min(.02))-torch.log(self.reference.clamp_min(.02))).abs().mean()/math.log(2.)


class SoundObjective(CaptureObjective):
    def __init__(self,target,f0,voiced,hop=240,sample_rate=48000,modulation_weight=0.):
        super().__init__(target,f0,voiced,hop,sample_rate)
        self.modulation_weight=modulation_weight
        self.modulation=EnvelopeModulationLoss(target,f0,voiced,hop,sample_rate) if modulation_weight else None

    def forward(self,wave):
        terms=super().forward(wave)
        if self.modulation is not None:
            terms['modulation']=self.modulation(wave)
            terms['total']=terms['total']+self.modulation_weight*terms['modulation']
        return terms
