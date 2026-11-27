import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from opensv_train.__main__ import parser
from opensv_train.clean_workflow import prepare_run, validation_from_run
from opensv_train.data import Phone, Phrase, Utterance, split_recordings
from opensv_train.train import Trainer, TrainConfig, level_gain
from opensv_train.voice import Voice
from opensv_train.vocoder_analysis import phrase_target_key
from opensv_train.webui import build_argv, command_schema


def phrase(name='take', start=0.):
    count=8
    audio=np.sin(np.arange(7200)*2*np.pi*220/48000).astype(np.float32)*.1
    phones=[Phone('english','aa',start,start+.04)]
    utterance=Utterance(name,audio,phones,None,np.arange(30)*.005,np.full(30,220.))
    return Phrase(utterance,start,start+.04,phones,phone_frames=[count])


def test_recording_split_prevents_phrase_leakage():
    phrases=[phrase(str(i),start) for i in range(10) for start in (0.,.04)]
    train,validation=split_recordings(phrases,.2,17)
    assert len(train)==16 and len(validation)==4
    assert not ({p.utterance.name for p in train}&{p.utterance.name for p in validation})
    assert [p.utterance.name for p in split_recordings(phrases,.2,17)[1]]==[p.utterance.name for p in validation]


def test_cli_and_generated_webui_share_clean_options():
    root=parser()
    command=next(c for c in command_schema(root) if c['name']=='finetune')
    values=dict(voice='base.nofs',data='data',output='new.nofs',language='en',run='run',feature_level=True,
                capture_only=True,capture_iterations='175',capture_lr='.02')
    arguments=root.parse_args(build_argv(command,values))
    assert arguments.feature_level and arguments.capture_only
    assert arguments.capture_iterations==175 and arguments.capture_lr==.02
    alias=root.parse_args(['finetune','--voice','base','--data','data','--output','new','--language','en','--feature-level'])
    assert alias.feature_level


def test_manifest_rejects_changed_inputs_and_preserves_validation(tmp_path,voice_path):
    voice=Voice.load(voice_path)
    config=TrainConfig(feature_level=True)
    train,validation=[phrase('train')],[phrase('validation')]
    run=tmp_path/'run';output=tmp_path/'new'
    prepare_run(run,voice,train,validation,config,output,'New')
    config.steps+=100
    prepare_run(run,voice,train,validation,config,output,'New')
    assert validation_from_run(train+validation,run)==validation
    changed=copy.deepcopy(validation)
    changed[0].utterance.audio[3]+=.1
    with pytest.raises(ValueError,match='dataset changed'):
        prepare_run(run,voice,train,changed,config,output,'New')
    with pytest.raises(ValueError,match='validation phrases'):
        validation_from_run(train,run)


def test_capture_cache_survives_restart_before_weights_restore(tmp_path,voice_path,monkeypatch):
    import opensv_train.vocoder_analysis as analysis
    calls=[]
    def fit(vocoder,audio,hz,voiced,timing,initial_frames,**kwargs):
        calls.append(initial_frames.detach().cpu().clone())
        frames=initial_frames.detach().clone()
        frames[:,0]=torch.from_numpy(voiced.astype(np.float32)).to(frames.device)
        frames[:,1]=torch.from_numpy(hz.astype(np.float32)).to(frames.device)
        return frames
    monkeypatch.setattr(analysis,'extract_target_frames',fit)
    config=TrainConfig(feature_level=True,capture_cache=str(tmp_path/'captures'),capture_only=True,fixed_noise=True)
    first=Trainer(Voice.load(voice_path),[phrase()],[],config,log=lambda _:None)
    assert isinstance(first.optimizer,torch.optim.Adam)
    first.run()
    assert len(calls)==1
    # A new process must reuse the original capture before restoring its weights.
    resumed=Trainer(Voice.load(voice_path),[phrase()],[],config,log=lambda _:None)
    resumed.run({'step':2})
    assert len(calls)==1
    assert len(list((tmp_path/'captures').glob('*.npz')))==1


def test_incompatible_training_modes_fail_early(voice_path):
    with pytest.raises(ValueError,match='fixed vocoder'):
        Trainer(Voice.load(voice_path),[],[],TrainConfig(feature_level=True,models=('vocoder',)))
    with pytest.raises(ValueError,match='experimental audio'):
        Trainer(Voice.load(voice_path),[],[],TrainConfig(feature_level=True,use_formant_loss=True))


def test_automatic_loudness_matching_is_repeatable_for_resume(voice_path):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    voice=Voice.load(voice_path).to(device).eval().requires_grad_(False)
    phrases=[phrase()]
    first=level_gain(voice,phrases,device)
    assert level_gain(voice,phrases,device)==first
    assert np.isfinite(first) and first>0


def test_default_audio_training_uses_the_reconstruction_sound_objective(voice_path):
    from opensv_train.capture_loss import CaptureObjective
    p=phrase();device='cuda' if torch.cuda.is_available() else 'cpu'
    voice=Voice.load(voice_path).to(device)
    trainer=Trainer(voice,[p],[],TrainConfig(params='embeddings',fixed_noise=True,device=device),log=lambda _:None)
    assert trainer.spectral is None
    hz,voiced=p.frame_f0();f0=torch.from_numpy(hz.astype(np.float32)).to(device)
    with torch.no_grad():
        frames=voice.acoustic(p.timed_phonemes(),f0.log(),seed=5489).frames
        wave=voice.vocoder(frames,deterministic_noise=True).samples
        expected=CaptureObjective(torch.from_numpy(p.audio()).to(device),f0,torch.from_numpy(voiced).to(device))(wave)
        actual=trainer.acoustic_terms(p,False,full=True)
    for key in ('total','shape','harmonic_noise','level'):
        torch.testing.assert_close(actual[key],expected[key])


def test_clean_training_can_correct_audio_when_feature_distance_is_zero(voice_path):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    p=phrase()
    voice=Voice.load(voice_path).to(device)
    config=TrainConfig(feature_level=True,feature_audio_weight=1.,feature_guide_weight=.1,
                       voicing_weight=0.,segment_frames=p.frames,device=device,params='embeddings',fixed_noise=True)
    trainer=Trainer(voice,[p],[],config,log=lambda _:None)
    hz,voiced=p.frame_f0()
    with torch.no_grad():
        captured=voice.acoustic(p.timed_phonemes(),torch.from_numpy(np.log(hz).astype(np.float32)).to(device),seed=5489).frames.cpu()
    captured[:,0]=torch.from_numpy(voiced.astype(np.float32))
    trainer.target_frames[phrase_target_key(p)]=captured
    terms=trainer.acoustic_terms(p,False,full=True)
    assert float(terms['feature'].detach())<1e-6
    assert float(terms['total'].detach())>.01
    terms['acoustic'].backward()
    gradients=[p.grad for p in trainer.parameters if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert sum(float(g.abs().sum()) for g in gradients)>0
    assert all(p.grad is None for p in voice.vocoder.parameters())
    # Legacy feature distance cannot see this audible error.
    trainer.config.feature_audio_weight=0
    legacy=trainer.acoustic_terms(p,False,full=True)
    assert float(legacy['total'].detach())<1e-6


def test_clean_sound_loss_keeps_continuous_phrase_state(voice_path):
    from opensv_train.capture_loss import CaptureObjective
    count=96;device='cuda' if torch.cuda.is_available() else 'cpu'
    audio=(.1*np.sin(np.arange(count*240)*2*np.pi*220/48000)).astype(np.float32)
    phones=[Phone('english','aa',0.,count*.005)]
    utterance=Utterance('continuous',audio,phones,None,np.arange(count)*.005,np.full(count,220.))
    p=Phrase(utterance,0.,count*.005,phones,phone_frames=[count])
    voice=Voice.load(voice_path).to(device)
    cfg=TrainConfig(feature_level=True,segment_frames=16,voicing_weight=0.,params='embeddings',fixed_noise=True,device=device)
    trainer=Trainer(voice,[p],[],cfg,log=lambda _:None)
    hz,voiced=p.frame_f0();hz=torch.from_numpy(hz.astype(np.float32)).to(device);mask=torch.from_numpy(voiced).to(device)
    with torch.no_grad():
        out=voice.acoustic(p.timed_phonemes(),torch.log(hz),seed=5489)
        frames=out.frames.clone();frames[:,0]=mask;frames[:,1]=hz
        full_wave=voice.vocoder(frames,deterministic_noise=True).samples
        reference=CaptureObjective(torch.from_numpy(audio).to(device),hz,mask)(full_wave)['total']
    trainer.target_frames[phrase_target_key(p)]=frames.detach().cpu()
    actual=trainer.acoustic_terms(p,False,full=False)['total']
    torch.testing.assert_close(actual,reference,rtol=1e-5,atol=1e-6)
