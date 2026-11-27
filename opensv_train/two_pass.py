"""Resumable initial voice training followed by acoustic spectral refinement."""
from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import hashlib
import json
from pathlib import Path

import torch

from .atomic_files import atomic_json
from .clean_workflow import detail_output_path, phrase_identity
from .data import load_dataset, make_phrases, read_phoneme_map, split_recordings
from .voice import Voice, load_voice
from .vocoder_analysis import phrase_target_key


def _signature(path):
    files = load_voice(path)
    paths = [files.path, *files.info.models.values()] if files.info is not None else [files.path]
    return dict(files={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                models={role: hashlib.sha256(model.serialize()).hexdigest() for role, model in files.models.items()})


def _initial_output(output, info_voice):
    path = Path(output)
    return path.with_name(path.name+' Initial') if info_voice else path.with_name(path.stem+' Initial'+path.suffix)


def _release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _prosody_signature(path):
    files = load_voice(path)
    return dict(models={role: hashlib.sha256(files.models[role].serialize()).hexdigest() for role in ('duration', 'pitch')},
                controls=None if files.info is None else dict(duration=files.info.duration_voice.tolist(), pitch=files.info.pitch_speaker.tolist()))


def _note_identity(phrase):
    return dict(key=list(phrase_target_key(phrase)),
                notes=None if phrase.utterance.notes is None else [dataclasses.asdict(n) for n in phrase.utterance.notes],
                phones=[dataclasses.asdict(p) for p in phrase.phones],
                syllables=None if phrase.syllables is None else [dataclasses.asdict(s) for s in phrase.syllables],
                targets=phrase.syllable_targets, tuning=phrase.utterance.tuning,
                rap=phrase.utterance.rap, train_pitch=phrase.utterance.train_pitch)


def run_two_pass(arguments, train_pass, evaluate):
    a = arguments
    selected = set(a.models.split(','))
    if not a.run or not a.data or a.speaker or 'acoustic' not in selected or selected - {'acoustic', 'duration', 'pitch'} or a.params != 'all':
        raise ValueError('Two-pass training needs --run, one --data dataset, acoustic with optional duration/pitch, and --params all; the vocoder stays fixed')
    if a.seconds is not None or a.capture_only or a.pitch_transpose or a.final_version:
        raise ValueError('Two-pass training uses step counts; capture-only and pitch transposition are separate workflows')
    if a.audio_objective != 'reconstruction' or any((a.variance_features, a.adversarial, a.formant_loss,
            a.harmonic_loss, a.harmonic_consistency, a.modulation_weight, a.noise_aug, a.dropout_aperiodic)):
        raise ValueError('Two-pass training uses reconstruction followed by spectral detail; turn off separate experimental audio options')
    if min(a.steps, a.detail_steps, a.batch, a.detail_batch, a.evaluate_every, a.log_every, a.capture_iterations) < 1:
        raise ValueError('Two-pass step counts, batch sizes, intervals and capture iterations must be positive')
    if min(a.detail_lr, a.capture_lr, a.lr if a.lr is not None else 5e-5) <= 0 or min(a.detail_lr_end, a.detail_anchor, a.anchor) < 0:
        raise ValueError('Two-pass learning rates must be positive; final rate and anchors must be nonnegative')
    if a.feature_critic_warmup < 0 or min(a.feature_adversarial_weight, a.feature_matching_weight) < 0:
        raise ValueError('Spectral-detail preparation and feedback weights must be nonnegative')
    if a.lr_end is not None and a.lr_end < 0 or a.feature_audio_weight is not None and a.feature_audio_weight < 0 or a.feature_guide_weight < 0:
        raise ValueError('Final learning rate and feature weights must be nonnegative')
    if a.validation <= 0:
        raise ValueError('Two-pass training needs held-out recordings; choose a positive --validation')
    run = Path(a.run).expanduser().resolve()
    output = Path(a.output).expanduser().resolve()
    voice = Voice.load(a.voice)
    if a.vendor is not None and voice.files.info is None:
        raise ValueError('--vendor needs an info.<version>.nofs starting voice')
    source = voice.files.path.resolve()
    initial_output = _initial_output(output, voice.files.info is not None)
    candidate_output = detail_output_path(output, voice.files.info is not None)
    if source in (output, initial_output, candidate_output) or source.parent in (output, initial_output, candidate_output):
        raise ValueError('Choose separate new outputs for two-pass training; keep the starting voice separate')
    if a.flat:
        from .flat_compare import check_setup
        if a.flat_max_phrases < 1 or a.flat_timeout <= 0 or not 0 <= a.flat_seed <= 0xffffffff:
            raise ValueError('Flat comparison needs a positive phrase count/timeout and a valid sound seed')
        check_setup(a.flat, a.flat_library, [voice], a.flat_out or run/'flat_comparison')
    mapping = read_phoneme_map(a.phoneme_map)
    utterances = load_dataset(a.data, a.language, mapping, f0_method='praat' if a.praat else 'rmvpe',
        rap=a.rap, skip_pitch_modes=tuple(x for x in a.skip_pitch_modes.split(',') if x))
    phrases = [p for u in utterances for p in make_phrases(u)]
    train, validation = split_recordings(phrases, a.validation, a.seed)
    if not train or not validation:
        raise ValueError('Two-pass training needs separate training and validation recordings')
    for role in selected & {'duration', 'pitch'}:
        def usable(p):
            return bool(p.syllables) and (role == 'duration' or p.utterance.train_pitch and p.pitch_example()[3].any())
        if not any(usable(p) for p in train) or not any(usable(p) for p in validation):
            raise ValueError(f'Requested {role} training needs usable note labels and phoneme-to-note alignment in both training and held-out recordings; check the annotations, split or selected models')
    from .__main__ import _check_phonemes, _flat_phrases
    _check_phonemes(voice, phrases)
    if a.vocal_modes is not None:
        voice.set_vocal_modes([name for name in a.vocal_modes.split(',') if name])
    unknown = {u.style for u in utterances if u.style} - set(voice.acoustic.vocal_modes)
    if unknown:
        raise ValueError('Add dataset styles with --vocal-modes: '+', '.join(sorted(unknown)))
    if a.flat and any(not 1 <= p.frames <= 4096 for p in _flat_phrases(validation, a.flat_max_phrases)):
        raise ValueError('Direct Flat comparison needs held-out phrases no longer than 20.48 seconds')
    # Loudness must not be remeasured against the newly adapted voice in pass 2.
    # The standard default uses the original source as a shared reference.
    level_reference = None if a.keep_level else a.level_reference or str(source)
    common = copy.copy(a)
    common.two_pass = False
    common.seconds = None
    common.flat = None
    common.flat_out = None
    common.history = None
    common.final_version = None
    common.save_best = True
    common._recording_split = True
    common._preserve_input_ranges = True
    common.level_reference = level_reference
    first = copy.copy(common)
    first.output, first.run = str(initial_output), str(run/'initial')
    display_name = a.name or (output.name if voice.files.info is not None else output.stem)
    first.name = display_name+' Initial'
    first.history = str(run/'initial/history.json')
    first.feature_level = first.spectral_detail = first.capture_only = False
    first.capture_cache = None
    first.lr = a.lr if a.lr is not None else 5e-5
    first.lr_end = a.lr_end if a.lr_end is not None else 1e-5
    first.optimizer = 'adam' if a.optimizer == 'auto' else a.optimizer
    second = copy.copy(common)
    second.models = 'acoustic'
    second.output, second.run = str(output), str(run/'detail')
    second.name, second.history = display_name, str(run/'detail/history.json')
    second.feature_level = second.spectral_detail = True
    second.capture_only = False
    second.steps, second.lr, second.lr_end = a.detail_steps, a.detail_lr, a.detail_lr_end
    second.anchor, second.batch, second.warmup = a.detail_anchor, a.detail_batch, 0
    second.optimizer = 'adam'
    second.capture_cache = a.capture_cache or str(run/'detail/captures')
    locked = ('models', 'params', 'steps', 'lr', 'lr_end', 'optimizer', 'warmup', 'anchor', 'batch', 'seed',
              'validation', 'device', 'segment_frames', 'voicing_weight', 'consonant_weight', 'keep_level',
              'gain', 'level_reference', 'praat', 'phoneme_map', 'vocal_modes', 'version', 'name',
              'capture_cache', 'capture_iterations', 'capture_lr', 'feature_audio_weight', 'feature_guide_weight',
              'feature_adversarial_weight', 'feature_matching_weight', 'feature_critic_warmup')
    identity = dict(format=1, workflow='initial_then_spectral_detail', source=_signature(source),
        output=str(output), initial_output=str(initial_output), detail_output=str(candidate_output),
        initial={key: getattr(first, key) for key in locked}, detail={key: getattr(second, key) for key in locked},
        train=[phrase_identity(p) for p in train], validation=[phrase_identity(p) for p in validation])
    if a.vendor is not None:
        identity['initial']['vendor'] = identity['detail']['vendor'] = a.vendor
    if selected & {'duration', 'pitch'}:
        identity['note_annotations'] = [_note_identity(p) for p in phrases]
    identity_path = run/'two_pass.json'
    if identity_path.exists():
        if not a.resume:
            raise ValueError('This two-pass run already exists; use --resume with the same settings or choose a new run')
        if json.loads(identity_path.read_text(encoding='utf-8')) != identity:
            raise ValueError('Two-pass source, dataset or training settings changed; use the original settings or a new run')
    else:
        if a.resume:
            raise ValueError('No two-pass manifest was found to resume; choose the original run folder')
        if run.exists() and any(run.iterdir()):
            raise ValueError('Choose a new empty run folder for two-pass training')
        for path in (output, initial_output, candidate_output):
            if path.is_file() or path.is_dir() and any(path.glob('info.*.nofs')):
                raise ValueError('A two-pass output already contains a voice; choose a new voice name and output')
        run.mkdir(parents=True, exist_ok=True)
        atomic_json(identity_path, identity)
        # Existing CLI and GUI evaluation can use the same whole-recording split.
        atomic_json(run/'clean_features.json', dict(format=1, workflow='two_pass_split',
                    train=identity['train'], validation=identity['validation']))
    source_vocoder = identity['source']['models']['vocoder']
    del voice, utterances, phrases, train, validation
    _release_memory()
    stage = 'initial'
    try:
        marker = run/'initial_result.json'
        print('Training pass 1/2: initial voice', flush=True)
        atomic_json(run/'status.json', dict(stage='initial', pass_number=1, total_passes=2))
        if marker.exists():
            initial = json.loads(marker.read_text(encoding='utf-8'))
            if _signature(initial['voice']) != initial['signature']:
                raise ValueError('The saved initial voice changed; restore it or choose a new run')
            print('Initial pass already complete; using its saved voice.', flush=True)
        else:
            first.resume = a.resume and (Path(first.run)/'state.pt').exists()
            result = train_pass(first)
            path = result['voices'][None]
            initial = dict(voice=path, signature=_signature(path))
            if initial['signature']['models']['vocoder'] != source_vocoder:
                raise RuntimeError('Initial pass changed the fixed vocoder')
            atomic_json(marker, initial)
        _release_memory()
        initial_prosody = _prosody_signature(initial['voice'])
        stage = 'detail'
        print('Training pass 2/2: spectral detail', flush=True)
        atomic_json(run/'status.json', dict(stage='detail', pass_number=2, total_passes=2, initial=initial['voice']))
        second.voice = initial['voice']
        second.resume = a.resume and (Path(second.run)/'state.pt').exists()
        detail_marker = run/'detail_result.json'
        if detail_marker.exists():
            detail = json.loads(detail_marker.read_text(encoding='utf-8'))
            if any(_signature(path) != detail['signatures'][key] for key, path in detail['voices'].items()):
                raise ValueError('A saved second-pass voice changed; restore it or choose a new run')
            print('Detail pass already complete; using its saved voices.', flush=True)
        else:
            result = train_pass(second)
            paths = dict(best=result['voices'][None], detail=result['detail_voices'][None])
            signatures = {key: _signature(path) for key, path in paths.items()}
            if any(s['models']['vocoder'] != source_vocoder for s in signatures.values()):
                raise RuntimeError('Second pass changed the fixed vocoder')
            detail = dict(voices=paths, signatures=signatures)
            atomic_json(detail_marker, detail)
        if any(_prosody_signature(path) != initial_prosody for path in detail['voices'].values()):
            raise RuntimeError('The acoustic-only detail pass changed duration or pitch models or speaker controls')
        _release_memory()
        if a.flat:
            stage = 'comparing'
            atomic_json(run/'status.json', dict(stage=stage, pass_number=2, total_passes=2))
            evaluate(argparse.Namespace(voice=[a.voice, initial['voice'], detail['voices']['best'], detail['voices']['detail']],
                data=a.data, language=a.language, phoneme_map=a.phoneme_map, validation=a.validation, seed=a.seed,
                device=a.device, split_run=str(run), out=a.flat_out or str(run/'flat_comparison'),
                max_phrases=a.flat_max_phrases, praat=a.praat, models='acoustic', flat=a.flat,
                flat_library=a.flat_library, flat_timeout=a.flat_timeout, flat_seed=a.flat_seed))
        final = dict(stage='complete', initial=initial['voice'], best=detail['voices']['best'],
                     detail=detail['voices']['detail'], vocoder_unchanged=True,
                     comparison=(a.flat_out or str(run/'flat_comparison')) if a.flat else None)
        if a.history:
            atomic_json(Path(a.history), {key: json.loads((run/key/'history.json').read_text(encoding='utf-8'))
                                        for key in ('initial', 'detail')})
        atomic_json(run/'result.json', final)
        atomic_json(run/'status.json', final)
        print('Two-pass training complete.', flush=True)
        print('saved '+final['best'], flush=True)
        print('Detail candidate saved: '+final['detail'], flush=True)
        print('Initial voice saved: '+final['initial'], flush=True)
        return final
    except BaseException as error:
        atomic_json(run/'status.json', dict(stage='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                    active_pass=stage, error=str(error), resume='Use the same command with --resume'))
        raise
