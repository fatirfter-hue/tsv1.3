import torch
from opensv_train.modulation_loss import EnvelopeModulationLoss
from opensv_train.__main__ import parser


def test_detects_excess_pitch_rate_pulsing_and_pushes_it_towards_reference():
    count=96;time=torch.arange(count*240)/48000
    carrier=torch.cos(time*2*torch.pi*6000)
    pulse=torch.cos(time*2*torch.pi*220)
    target=(1+.2*pulse)*carrier
    strength=torch.tensor(.8,requires_grad=True)
    fake=(1+strength*pulse)*carrier
    loss=EnvelopeModulationLoss(target,torch.full((count,),220.),torch.ones(count,dtype=torch.bool))
    assert loss(target)<1e-6
    error=loss(fake);error.backward()
    assert error>.1 and torch.isfinite(strength.grad) and strength.grad>0


def test_silence_and_phrases_without_voicing_have_finite_gradients():
    count=96
    for voiced in [torch.zeros(count,dtype=torch.bool),torch.ones(count,dtype=torch.bool)]:
        target=torch.zeros(count*240);prediction=target.clone().requires_grad_(True)
        loss=EnvelopeModulationLoss(target,torch.full((count,),220.),voiced)(prediction)
        loss.backward()
        assert loss==0 and torch.isfinite(prediction.grad).all()


def test_pulse_matching_is_explicit_in_cli_and_shared_webui():
    from opensv_train.webui import command_schema,build_argv
    command=next(c for c in command_schema(parser()) if c['name']=='finetune')
    values=dict(voice='source',data='dataset',language='en',output='new',modulation_weight='1')
    args=parser().parse_args(build_argv(command,values))
    assert args.modulation_weight==1.
