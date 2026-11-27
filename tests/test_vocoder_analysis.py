from types import SimpleNamespace

import numpy as np
import torch

from opensv_train.capture_loss import CaptureObjective
from opensv_train.vocoder_analysis import phrase_target_key, extract_target_frames
from opensv_train.vocoder import Vocoder
from opensv_train.voice import load_voice


def test_capture_objective_cannot_improve_by_turning_down_volume():
    t=torch.arange(24000)/48000
    signal=.2*torch.sin(2*torch.pi*220*t)
    objective=CaptureObjective(signal,torch.full((100,),220.),torch.ones(100,dtype=torch.bool))
    assert objective(signal)['total'] < 1e-5
    assert objective(signal*.25)['total'] > .5
    shifted=.2*torch.sin(2*torch.pi*220*t+1.)
    assert objective(shifted)['total'] < objective(signal*.25)['total']


def test_phrase_keys_distinguish_segments_and_speakers():
    def key(start,speaker=None):
        phrase=SimpleNamespace(utterance=SimpleNamespace(name='001',speaker=speaker),start=start,frames=100,transpose=0)
        return phrase_target_key(phrase)
    assert key(0)!=key(1) and key(0)!=key(0,'other')


def test_capture_improves_known_representable_audio_without_changing_pitch(voice_path):
    voice=load_voice(voice_path)
    model=Vocoder(voice.models['vocoder']).eval().requires_grad_(False)
    reference=np.load('tests/fixtures/flat_vocoder.npz')['input'][:32].copy()
    frames=torch.from_numpy(reference)
    with torch.no_grad():target=model(frames).samples
    initial=frames.clone();initial[:,3]+=.05
    objective=CaptureObjective(target,frames[:,1],torch.ones(32,dtype=torch.bool))
    with torch.no_grad():before=float(objective(model(initial).samples)['total'])
    captured=extract_target_frames(model,target,reference[:,1],np.ones(32,bool),model._timing(reference[:,1]),
                                   initial_frames=initial,iterations=8,lr=.001,device='cpu')
    with torch.no_grad():after=float(objective(model(captured).samples)['total'])
    assert after < before
    torch.testing.assert_close(captured[:,1],frames[:,1],rtol=0,atol=0)
    assert torch.isfinite(captured).all()
    assert all(p.grad is None for p in model.parameters())
