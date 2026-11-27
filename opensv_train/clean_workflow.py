"""Run identity and dataset splits for reusable clean-feature training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .capture_cache import capture_context
from .atomic_files import atomic_json
from .vocoder_analysis import phrase_target_key


def phrase_identity(phrase):
    digest = hashlib.sha256()
    hz, voiced = phrase.frame_f0()
    for value in (phrase.audio(), hz, voiced):
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    phones = [vars(p) for p in phrase.timed_phonemes()]
    digest.update(json.dumps(dict(phones=phones, style=phrase.utterance.style), sort_keys=True).encode())
    return dict(key=list(phrase_target_key(phrase)), input_sha256=digest.hexdigest())


def detail_output_path(output, info_voice=True):
    output = Path(output)
    return output.with_name(output.name + ' Detail') if info_voice else output.with_name(output.stem + ' Detail' + output.suffix)


def prepare_run(run, voice, train, validation, config, output, name, *, vendor=None):
    """An interrupted capture can resume; a changed dataset needs a new run."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    sources = [voice.files.path, *[speaker.files.path for speaker in voice.speakers.values()]]
    document = dict(format=1, source_files={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    source_models={role: hashlib.sha256(model.serialize()).hexdigest() for role, model in voice.files.models.items()},
                    capture=capture_context(voice, config),
                    output=str(Path(output).resolve()), name=name,
                    sound_objective='full_phrase_capture_v2',
                    training={key: getattr(config, key) for key in ('models', 'params', 'seed', 'optimizer', 'learning_rate',
                              'lr_end', 'anchor', 'batch', 'fixed_noise', 'voicing_weight', 'warmup',
                              'feature_audio_weight', 'feature_guide_weight', 'segment_frames', 'audio_objective','modulation_weight',
                              'use_adversarial', 'adversarial_weight','adversarial_warmup')},
                    train=[phrase_identity(p) for p in train], validation=[phrase_identity(p) for p in validation])
    if vendor is not None:
        document['vendor'] = vendor
    if config.spectral_detail:
        document['training'].update({key: getattr(config, key) for key in
            ('spectral_detail', 'feature_adversarial_weight', 'feature_matching_weight', 'feature_critic_warmup')})
        document['detail_output'] = str(detail_output_path(output, voice.files.info is not None).resolve())
    # JSON canonicalization also converts tuples to lists for equality on resume.
    document = json.loads(json.dumps(document))
    path = run / 'clean_features.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != document:
            raise ValueError('Clean-feature run settings, source voice, or dataset changed. Use a new --run folder; resume with the original inputs.')
    else:
        if (run / 'state.pt').exists():
            raise ValueError('This run contains a checkpoint from another training method. Use a new --run folder.')
        destinations = [Path(output) / speaker for speaker in voice.speakers] if voice.speakers else [Path(output)]
        if config.spectral_detail:
            destinations.append(Path(document['detail_output']))
        if any(destination.is_file() or (destination.is_dir() and any(destination.glob('info.*.nofs'))) for destination in destinations):
            raise ValueError('The clean-feature output already contains a voice. Choose a separate new output and run folder.')
        atomic_json(path, document)
    return document


def validation_from_run(phrases, run):
    document = json.loads((Path(run) / 'clean_features.json').read_text(encoding='utf-8'))
    keys = {tuple(entry['key']) for entry in document['validation'] if not entry['key'][-1]}
    selected = [p for p in phrases if phrase_target_key(p) in keys]
    if {phrase_target_key(p) for p in selected} != keys:
        raise ValueError('Dataset does not contain the validation phrases saved in this clean-feature run')
    return selected
