import numpy as np
import torch

from opensv_train.data import load_dataset, make_phrases
from opensv_train.pitch_search import PitchSource, apply, search
from opensv_train.synthetic import render_dataset
from opensv_train.voice import Voice


def _speaker(voice: Voice) -> torch.nn.Parameter:
    speaker = voice.pitch.speaker
    return speaker if isinstance(speaker, torch.nn.Parameter) else speaker.value


def test_search_finds_the_pitch_embedding_a_dataset_was_sung_with(voice_path, tmp_path):
    teacher = Voice.load(voice_path)
    own = _speaker(teacher).detach().numpy().copy()
    shift = np.random.default_rng(0).normal(0.0, 3.0 * own.std(), own.shape).astype(np.float32)
    with torch.no_grad():
        _speaker(teacher).copy_(torch.from_numpy(own + shift))
    render_dataset(teacher, tmp_path / "data", phrases=4, seed=3, log=lambda message: None)
    phrases = [phrase for utterance in load_dataset(tmp_path / "data", "japanese") for phrase in make_phrases(utterance) if phrase.syllables]

    student = Voice.load(voice_path)
    source = PitchSource("own", student.files.models["pitch"], student.files.info.models["pitch"] if student.files.info else None)
    vectors = [("own", own), ("sung", own + shift), ("opposite", own - shift)]
    ranked = search(student, [source], vectors, phrases, torch.device("cpu"), screen_phrases=4, keep=3, final_phrases=4, log=lambda message: None)
    assert ranked[0].vector_label == "sung"

    apply(student, ranked[0])
    output = tmp_path / "databases" / "Searched" if student.files.info else tmp_path / "voice.nofs"
    saved = student.save(output, version="101")
    assert np.allclose(_speaker(Voice.load(saved)).detach().numpy(), own + shift)
