"""Phase-insensitive shape and harmonic supervision with a separate level term."""
import torch
from torch import nn
import torch.nn.functional as F

from .harmonic_loss import HarmonicNoiseLoss
from .losses import mel_filterbank


class CaptureObjective(nn.Module):
    def __init__(self, target, f0, voiced, hop=240, sample_rate=48000):
        super().__init__()
        self.hop = hop
        self.register_buffer('target', target.detach())
        self.register_buffer('f0', torch.as_tensor(f0, device=target.device, dtype=target.dtype))
        self.register_buffer('voiced', torch.as_tensor(voiced, device=target.device, dtype=torch.bool))
        self.register_buffer('target_rms', target.square().mean().sqrt().clamp_min(1e-9))
        self.register_buffer('target_envelope', self.envelope(target))
        self.register_buffer('mel', torch.from_numpy(mel_filterbank(sample_rate,2048,128,40.,16000.)).to(target))
        for size in (512,1024,2048):
            self.register_buffer(f'window{size}',torch.hann_window(size,device=target.device,dtype=target.dtype))
            self.register_buffer(f'reference{size}',self.magnitude(target,size).detach())
        self.harmonic = HarmonicNoiseLoss(samplerate=sample_rate,hop=hop)

    def envelope(self, wave):
        return F.avg_pool1d(wave.square()[None,None,:],4*self.hop,self.hop,2*self.hop).reshape(-1)

    def magnitude(self,wave,size):
        spectrum=torch.stft(wave,size,size//4,window=getattr(self,f'window{size}'),return_complex=True,pad_mode='constant')
        return torch.sqrt(spectrum.real.square()+spectrum.imag.square()+1e-9)

    @staticmethod
    def log_distance(prediction,reference):
        floor=reference.amax()*(10.**(-50./20.))+1e-7
        return (torch.log(prediction+floor)-torch.log(reference+floor)).abs().mean()

    def forward(self,wave):
        if wave.shape != self.target.shape:
            raise ValueError('Capture target and synthesis must have identical alignment/length')
        matched=wave*(self.target_rms/wave.square().mean().sqrt().clamp_min(1e-9))
        convergence=wave.new_zeros(());log_magnitude=wave.new_zeros(())
        for size in (512,1024,2048):
            prediction=self.magnitude(matched,size)
            reference=getattr(self,f'reference{size}')
            convergence=convergence+torch.linalg.norm(reference-prediction)/torch.linalg.norm(reference).clamp_min(1e-5)
            log_magnitude=log_magnitude+self.log_distance(prediction,reference)
            if size==2048:mel=self.log_distance(self.mel@prediction,self.mel@reference)
        shape=(convergence+log_magnitude)/3+mel
        harmonic=self.harmonic(wave,self.target,self.f0,self.voiced)
        floor=self.target_envelope.amax()*1e-4+1e-12
        level=(torch.log(self.envelope(wave)+floor)-torch.log(self.target_envelope+floor)).abs().mean()*.5
        return dict(total=shape+.8*harmonic+.5*level,shape=shape,harmonic_noise=harmonic,level=level)
