"""Spectral feedback reaches acoustic weights and survives resume/export."""
import copy
import json
import random

import numpy as np
import pytest
import torch

from opensv_train.feature_discriminator import FeatureDiscriminator, crop_pair, discriminator_loss, generator_feedback
from opensv_train.train import Trainer, TrainConfig
from opensv_train.voice import Voice
from opensv_train.vocoder_analysis import phrase_target_key
from test_clean_workflow import phrase


def test_feedback_updates_features_without_changing_critic_or_normalization():
    critic = FeatureDiscriminator()
    real, fake = torch.randn(19, 64), torch.randn(19, 64, requires_grad=True)
    condition = torch.randn(19, 2)
    before = {k: v.clone() for k, v in critic.state_dict().items()}
    a, b, c = crop_pair(real, fake, condition, random.Random(9))
    adversarial, matching = generator_feedback(critic, a, b, c)
    (.01*adversarial + .05*matching).backward()
    assert torch.isfinite(fake.grad).all() and fake.grad.abs().sum() > 0
    assert all(p.grad is None and p.requires_grad for p in critic.parameters())
    assert all(torch.equal(v, critic.state_dict()[k]) for k, v in before.items())
    assert critic.training
    fake.grad = None
    optimizer = torch.optim.Adam(critic.parameters(), lr=2e-4)
    discriminator_loss(critic, a, b, c).backward()
    optimizer.step()
    assert fake.grad is None
    assert any(not torch.equal(v, critic.state_dict()[k]) for k, v in before.items())


def test_spectral_detail_resume_and_frozen_vocoder(voice_path):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    p = phrase()
    config = TrainConfig(feature_level=True, spectral_detail=True, feature_audio_weight=0.,
                         feature_critic_warmup=2, steps=2, evaluate_every=1, seed=719, device=device)
    states, completed = [], []
    def make():
        voice = Voice.load(voice_path).to(device)
        trainer = Trainer(voice, [p], [p], config, log=lambda _: None,
                          on_checkpoint=lambda s: states.append(copy.deepcopy(s)), on_final=completed.append)
        hz, voiced = p.frame_f0()
        with torch.no_grad():
            frames = voice.acoustic(p.timed_phonemes(), torch.from_numpy(np.log(hz).astype(np.float32)).to(device), seed=5489).frames.cpu()
        frames[:, 0] = torch.from_numpy(voiced.astype(np.float32))
        trainer.target_frames[phrase_target_key(p)] = frames
        return trainer
    original = make()
    vocoder = original.voice.files.models['vocoder'].serialize()
    original.run()
    uninterrupted = states[-1]
    assert completed == [2]
    assert uninterrupted['feature_discriminator_optimizer']['state']
    assert all(p.grad is None for p in original.voice.vocoder.parameters())
    assert original.voice.export().models['vocoder'].serialize() == vocoder
    assert 'feature_adversarial' not in original.acoustic_terms(p, False, full=True)
    states_copy = copy.deepcopy(states[0])
    resumed = make()
    resumed.run(states_copy)
    restarted = states[-1]
    for first, second in zip(uninterrupted['weights']['acoustic'], restarted['weights']['acoustic']):
        torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)
    for key, value in uninterrupted['feature_discriminator'].items():
        torch.testing.assert_close(value, restarted['feature_discriminator'][key], atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match='no spectral-detail'):
        make().run({**states_copy, 'feature_discriminator': None})


def test_cli_exports_and_compares_detail_candidate(tmp_path, voice_path, monkeypatch):
    import opensv_train.__main__ as cli
    import opensv_train.vocoder_analysis as analysis
    p = phrase()
    monkeypatch.setattr(cli, 'load_dataset', lambda *a, **k: [p.utterance])
    monkeypatch.setattr(cli, 'make_phrases', lambda *a, **k: [p])
    monkeypatch.setattr(cli, 'split_recordings', lambda *a: ([p], [phrase('validation')]))
    def capture(vocoder, audio, hz, voiced, timing, initial_frames, **kwargs):
        frames = initial_frames.detach().clone()
        frames[:, 0] = torch.from_numpy(voiced.astype(np.float32)).to(frames.device)
        frames[:, 1] = torch.from_numpy(hz.astype(np.float32)).to(frames.device)
        return frames
    monkeypatch.setattr(analysis, 'extract_target_frames', capture)
    comparisons = []
    monkeypatch.setattr(cli, 'evaluate', comparisons.append)
    import opensv_train.flat_compare as flat
    monkeypatch.setattr(flat, 'check_setup', lambda *a: None)
    config = ['finetune', '--voice', voice_path, '--data', 'unused', '--language', 'en',
              '--output', str(tmp_path/'library/databases/Test'), '--name', 'Test', '--version', '112',
              '--run', str(tmp_path/'run'), '--clean-features', '--spectral-detail', '--keep-level',
              '--steps', '1', '--evaluate-every', '1', '--feature-critic-warmup', '1', '--flat',
              '--device', 'cuda' if torch.cuda.is_available() else 'cpu']
    arguments = cli.parser().parse_args(config)
    cli.finetune(arguments)
    best = tmp_path/'library/databases/Test/info.112.nofs'
    candidate = tmp_path/'library/databases/Test Detail/info.112.nofs'
    assert best.is_file() and candidate.is_file()
    assert comparisons[0].voice == [voice_path, str(best), str(candidate)]
    for output in (best, candidate):
        assert Voice.load(output).files.models['vocoder'].serialize() == Voice.load(voice_path).files.models['vocoder'].serialize()
    document = json.loads((tmp_path/'run/clean_features.json').read_text(encoding='utf-8'))
    assert document['training']['spectral_detail'] and not document['training']['fixed_noise']
    arguments.resume = True
    cli.finetune(arguments)


def test_invalid_detail_combinations_fail_before_training(voice_path):
    voice = Voice.load(voice_path)
    for change in ({'feature_level': False}, {'models': ('vocoder',)}, {'fixed_noise': True},
                   {'use_adversarial': True}, {'params': 'embeddings'}):
        with pytest.raises(ValueError, match='[Ss]pectral detail|spectral detail'):
            Trainer(voice, [], [], TrainConfig(**{'feature_level': True, 'spectral_detail': True, **change}))
