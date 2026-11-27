"""Actual Flat acoustic neural captures; the licensed voice is supplied locally."""
import hashlib
import json

import numpy as np
import pytest
import torch

from opensv_train.acoustic import TimedPhoneme
from opensv_train.voice import Voice


def model_and_reference(voice_path):
    voice=Voice.load(voice_path)
    archive=np.load('tests/fixtures/flat_acoustic_tsts.npz')
    digest=hashlib.sha256(voice.files.models['acoustic'].serialize()).hexdigest()
    if digest!=str(archive['acoustic_sha256']):
        pytest.skip('Native acoustic fixture requires the locally supplied current TSTS model')
    return voice.acoustic,archive


def test_phone_encoder_uses_actual_flat_arithmetic(voice_path):
    model,reference=model_and_reference(voice_path)
    model.eval().requires_grad_(False)
    x=torch.from_numpy(reference['phoneme_encoder_input'])
    with torch.no_grad():actual=model.phoneme_encoder(x).numpy()
    np.testing.assert_array_equal(actual,reference['phoneme_encoder_native'])
    model.set_native_quantization(False)
    with torch.no_grad():legacy=model.phoneme_encoder(x).numpy()
    assert np.max(abs(legacy-actual))>1e-5


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA acoustic stage regression')
def test_all_acoustic_neural_stages_match_flat_on_cuda(voice_path):
    model,reference=model_and_reference(voice_path)
    model.cuda().eval().requires_grad_(False)
    for key in reference.files:
        if not key.endswith('_input'):continue
        name=key[:-6];network=getattr(model,name)
        x=torch.from_numpy(reference[key]).cuda()
        condition_key=name+'_condition'
        condition=torch.from_numpy(reference[condition_key]).cuda() if condition_key in reference else None
        with torch.no_grad():actual=network(x,condition).cpu().numpy()
        np.testing.assert_array_equal(actual,reference[name+'_native'],err_msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA training gradient regression')
def test_native_acoustic_training_has_finite_gradients(voice_path):
    model,_=model_and_reference(voice_path)
    model.cuda()
    output=model([TimedPhoneme('english','aa',16)],torch.full((16,),float(np.log(220.)),device='cuda'),seed=5489)
    output.normalized.square().mean().backward()
    gradients=[parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert sum(float(gradient.abs().sum()) for gradient in gradients)>0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA native conditioning regression')
def test_context_embedding_and_complete_acoustic_output_match_flat(voice_path):
    model,_=model_and_reference(voice_path)
    with np.load('tests/fixtures/flat_acoustic_context_tsts.npz') as reference:
        model.cuda().eval().requires_grad_(False)
        phones=[TimedPhoneme(**p) for p in json.loads(str(reference['phones']))]
        pitch=torch.from_numpy(reference['pitch']).cuda()
        with torch.no_grad():
            features=model.frame_features(phones,pitch).cpu().numpy()
            output=model(phones,pitch,seed=5489)
        # Flat's scalar cosine and CUDA cosine differ by a few float32 ULPs.
        np.testing.assert_allclose(features,reference['features'],atol=3e-7,rtol=0)
        np.testing.assert_array_equal(output.normalized.cpu().numpy(),reference['normalized'])
        np.testing.assert_array_equal(output.frames.cpu().numpy()[:,2:],reference['frames'][:,2:])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA/native context rounding regression')
def test_identical_context_avoids_quantization_boundary_amplification(voice_path):
    from types import SimpleNamespace
    from opensv_train.flat_compare import reference_with_native_context
    model,_=model_and_reference(voice_path)
    model.cuda().eval().requires_grad_(False)
    with np.load('tests/fixtures/flat_acoustic_rounding_tsts.npz') as reference:
        phones=[TimedPhoneme(**p) for p in json.loads(str(reference['phones']))]
        hz=np.exp(reference['pitch']).astype(np.float32)
        phrase=SimpleNamespace(utterance=SimpleNamespace(style=None),timed_phonemes=lambda:phones,
                               frame_f0=lambda:(hz,np.ones(len(hz),bool)))
        result,checks=reference_with_native_context(model,phrase,5489,reference['features'])
        np.testing.assert_array_equal(result.normalized.cpu().numpy(),reference['normalized'])
        assert checks['context_max_error']<1e-6
        # A materially different context must still fail before native audio is
        # accepted; sharing features does not relax voice/input verification.
        changed=reference['features'].copy();changed[0,0]+=.01
        with pytest.raises(ValueError,match='context differs'):
            reference_with_native_context(model,phrase,5489,changed)
