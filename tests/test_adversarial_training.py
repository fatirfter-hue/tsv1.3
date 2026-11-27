"""Adversarial feedback must train both sides and survive a checkpoint."""
import numpy as np
import pytest
import torch

from opensv_train.discriminator import Discriminator,discriminator_loss,generator_adversarial_loss
from opensv_train.train import Trainer,TrainConfig
from opensv_train.voice import Voice
from opensv_train.vocoder_analysis import phrase_target_key
from test_clean_workflow import phrase


def test_generator_feedback_reaches_audio_without_training_critic():
    torch.manual_seed(7)
    critic=Discriminator()
    fake=(torch.randn(4096)*.01).requires_grad_(True)
    real=torch.sin(torch.arange(4096)*.1)*.01
    loss=generator_adversarial_loss(critic,fake,real)
    loss.backward()
    assert torch.isfinite(fake.grad).all() and fake.grad.abs().sum()>0
    assert all(p.grad is None for p in critic.parameters())
    assert all(p.requires_grad for p in critic.parameters())


def test_critic_learns_without_backpropagating_into_fake_audio():
    critic=Discriminator();optimizer=torch.optim.Adam(critic.parameters(),lr=1e-4)
    before=next(critic.parameters()).detach().clone()
    fake=(torch.randn(4096)*.01).requires_grad_(True);real=torch.randn(4096)*.01
    loss=discriminator_loss(critic,real,fake);loss.backward();optimizer.step()
    assert fake.grad is None
    assert not torch.equal(before,next(critic.parameters()))


def test_silence_has_finite_adversarial_gradients():
    critic=Discriminator();fake=torch.zeros(2048,requires_grad=True)
    generator_adversarial_loss(critic,fake).backward()
    assert torch.isfinite(fake.grad).all()


def test_clean_training_updates_and_checkpoints_the_real_critic(voice_path):
    device='cuda' if torch.cuda.is_available() else 'cpu';p=phrase()
    voice=Voice.load(voice_path).to(device)
    cfg=TrainConfig(feature_level=True,use_adversarial=True,params='embeddings',fixed_noise=True,
                    steps=1,evaluate_every=1,adversarial_warmup=0,device=device)
    states=[];trainer=Trainer(voice,[p],[],cfg,log=lambda _:None,on_checkpoint=states.append)
    hz,voiced=p.frame_f0()
    with torch.no_grad():
        frames=voice.acoustic(p.timed_phonemes(),torch.from_numpy(np.log(hz).astype(np.float32)).to(device)).frames.cpu()
    frames[:,0]=torch.from_numpy(voiced.astype(np.float32))
    trainer.target_frames[phrase_target_key(p)]=frames
    before=next(trainer.discriminator.parameters()).detach().clone()
    terms=trainer.acoustic_terms(p,False,full=False)
    assert 'adversarial' in terms
    gradients=torch.autograd.grad(terms['adversarial'],trainer.parameters,allow_unused=True)
    assert any(g is not None and g.abs().sum()>0 for g in gradients)
    trainer.run()
    assert not torch.equal(before,next(trainer.discriminator.parameters()))
    assert states[0]['discriminator'] and states[0]['discriminator_optimizer']['state']
    assert 'adversarial' not in trainer.acoustic_terms(p,False,full=True)
