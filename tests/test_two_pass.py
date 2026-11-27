"""Automatic handoff, shared holdout, fixed vocoder and interruption recovery."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import opensv_train.__main__ as cli
import opensv_train.two_pass as workflow
from opensv_train.clean_workflow import validation_from_run
from opensv_train.vocoder_analysis import phrase_target_key
from opensv_train.voice import Voice
from test_clean_workflow import phrase


def setup(tmp_path, voice_path, monkeypatch):
    ps = [phrase('one'), phrase('two')]
    def load(*args, **kwargs):
        return [p.utterance for p in ps]
    def make(utterance):
        return [p for p in ps if p.utterance is utterance]
    for module in (cli, workflow):
        monkeypatch.setattr(module, 'load_dataset', load)
        monkeypatch.setattr(module, 'make_phrases', make)
    import opensv_train.vocoder_analysis as analysis
    captures = []
    def capture(vocoder, audio, hz, voiced, timing, initial_frames, **kwargs):
        captures.append(len(hz))
        frames = initial_frames.detach().clone()
        frames[:, 0] = torch.from_numpy(voiced.astype(np.float32)).to(frames.device)
        frames[:, 1] = torch.from_numpy(hz.astype(np.float32)).to(frames.device)
        return frames
    monkeypatch.setattr(analysis, 'extract_target_frames', capture)
    args = cli.parser().parse_args(['finetune', '--two-pass', '--voice', voice_path, '--data', 'unused',
        '--language', 'en', '--name', 'New Singer', '--version', '112', '--output', str(tmp_path/'library/databases/New Singer'),
        '--run', str(tmp_path/'run'), '--steps', '2', '--detail-steps', '2', '--evaluate-every', '1', '--log-every', '1',
        '--feature-critic-warmup', '1', '--capture-iterations', '1', '--keep-level',
        '--device', 'cuda' if torch.cuda.is_available() else 'cpu'])
    return args, ps, captures


def test_two_pass_handoff_shared_holdout_and_finished_resume(tmp_path, voice_path, monkeypatch):
    args, ps, captures = setup(tmp_path, voice_path, monkeypatch)
    calls = []
    trainer = cli.Trainer
    class ObservedTrainer(trainer):
        def __init__(self, voice, train, validation, config, **kwargs):
            calls.append(dict(source=str(voice.files.path), train=[phrase_target_key(p) for p in train],
                              validation=[phrase_target_key(p) for p in validation], config=config))
            super().__init__(voice, train, validation, config, **kwargs)
    monkeypatch.setattr(cli, 'Trainer', ObservedTrainer)
    comparisons = []
    monkeypatch.setattr(cli, 'evaluate', comparisons.append)
    import opensv_train.flat_compare as flat
    monkeypatch.setattr(flat, 'check_setup', lambda *a: None)
    args.flat = 'auto'
    result = cli.finetune(args)
    assert result['vocoder_unchanged'] and len(calls) == 2 and len(captures) == 2
    assert calls[1]['source'] == result['initial']
    assert calls[0]['train'] == calls[1]['train'] and calls[0]['validation'] == calls[1]['validation']
    assert {k[1] for k in calls[0]['train']}.isdisjoint(k[1] for k in calls[0]['validation'])
    assert not calls[0]['config'].feature_level and calls[1]['config'].spectral_detail
    assert calls[0]['config'].learning_rate == 5e-5 and calls[1]['config'].learning_rate == 2e-5
    assert calls[1]['config'].feature_audio_weight == 0.
    source_vocoder = Voice.load(voice_path).files.models['vocoder'].serialize()
    for key in ('initial', 'best', 'detail'):
        assert Path(result[key]).is_file()
        assert Voice.load(result[key]).files.models['vocoder'].serialize() == source_vocoder
    assert comparisons[0].voice == [voice_path, result['initial'], result['best'], result['detail']]
    assert len(validation_from_run(ps, args.run)) == 1
    args.resume = True
    cli.finetune(args)
    assert len(calls) == 2 and len(captures) == 2
    args.detail_steps += 1
    with pytest.raises(ValueError, match='settings changed'):
        cli.finetune(args)


def test_resume_after_initial_pass_without_training_it_again(tmp_path, voice_path, monkeypatch):
    args, _, captures = setup(tmp_path, voice_path, monkeypatch)
    calls = []
    def stop_before_detail(stage):
        calls.append(stage.feature_level)
        if stage.feature_level:
            raise KeyboardInterrupt()
        return cli.finetune(stage)
    with pytest.raises(KeyboardInterrupt):
        workflow.run_two_pass(args, stop_before_detail, lambda _: None)
    run = Path(args.run)
    assert (run/'initial_result.json').is_file() and not (run/'detail_result.json').exists()
    assert json.loads((run/'status.json').read_text())['active_pass'] == 'detail'
    args.resume = True
    result = workflow.run_two_pass(args, cli.finetune, lambda _: None)
    assert result['stage'] == 'complete' and calls == [False, True] and len(captures) == 2
    # A tampered intermediate export must never silently become the new source.
    path = Path(result['initial'])
    document = json.loads(path.read_text(encoding='utf-8'))
    document['name'] = 'Changed after training'
    path.write_text(json.dumps(document), encoding='utf-8')
    with pytest.raises(ValueError, match='initial voice changed'):
        cli.finetune(args)


def test_pipeline_resume_checks_dataset_and_rejects_existing_outputs(tmp_path, voice_path, monkeypatch):
    args, ps, _ = setup(tmp_path, voice_path, monkeypatch)
    output = Path(args.output)
    output.mkdir(parents=True)
    (output/'info.112.nofs').write_text('{}')
    with pytest.raises(ValueError, match='already contains a voice'):
        cli.finetune(args)
    assert not Path(args.run).exists()


def test_default_level_reference_is_shared_between_passes(tmp_path, voice_path, monkeypatch):
    args, _, _ = setup(tmp_path, voice_path, monkeypatch)
    args.keep_level = False
    stages = []
    def stop(stage):
        stages.append(stage)
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        workflow.run_two_pass(args, stop, lambda _: None)
    document = json.loads((Path(args.run)/'two_pass.json').read_text())
    assert document['initial']['level_reference'] == document['detail']['level_reference'] == str(Path(voice_path).resolve())
    args.resume = True
    args.data = 'same loader but altered audio'
    ps = workflow.load_dataset(None, None)
    ps[0].audio[0] += .1
    with pytest.raises(ValueError, match='dataset or training settings changed'):
        workflow.run_two_pass(args, stop, lambda _: None)


def test_resume_inside_initial_pass_uses_checkpoint(tmp_path, voice_path, monkeypatch, capsys):
    args, _, _ = setup(tmp_path, voice_path, monkeypatch)
    trainer = cli.Trainer
    stop = [True]
    class InterruptOnce(trainer):
        def __init__(self, *values, on_checkpoint=None, **kwargs):
            def checkpoint(state):
                on_checkpoint(state)
                if stop[0]:
                    stop[0] = False
                    raise KeyboardInterrupt()
            super().__init__(*values, on_checkpoint=checkpoint, **kwargs)
    monkeypatch.setattr(cli, 'Trainer', InterruptOnce)
    with pytest.raises(KeyboardInterrupt):
        cli.finetune(args)
    assert (Path(args.run)/'initial/state.pt').exists()
    assert not (Path(args.run)/'initial_result.json').exists()
    args.resume = True
    result = cli.finetune(args)
    assert result['stage'] == 'complete' and 'resumed at step 1' in capsys.readouterr().out


def test_resume_interrupted_feature_preparation_reuses_completed_capture(tmp_path, voice_path, monkeypatch):
    args, _, captures = setup(tmp_path, voice_path, monkeypatch)
    import opensv_train.vocoder_analysis as analysis
    original = analysis.extract_target_frames
    calls = [0]
    def interrupted(*a, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise KeyboardInterrupt()
        return original(*a, **kwargs)
    monkeypatch.setattr(analysis, 'extract_target_frames', interrupted)
    with pytest.raises(KeyboardInterrupt):
        cli.finetune(args)
    assert (Path(args.run)/'initial_result.json').is_file()
    assert len(list((Path(args.run)/'detail/captures').glob('*.npz'))) == 1
    args.resume = True
    result = cli.finetune(args)
    assert result['stage'] == 'complete' and len(captures) == 2 and calls[0] == 3


def test_generated_webui_exposes_two_pass_options():
    from opensv_train.webui import command_schema, build_argv
    root = cli.parser()
    schema = next(c for c in command_schema(root) if c['name'] == 'finetune')
    values = dict(voice='source', data='dataset', output='out', language='en', run='run',
                  two_pass=True, steps=2000, detail_steps=400, detail_lr=2e-5, detail_batch=2)
    args = root.parse_args(build_argv(schema, values))
    assert args.two_pass and args.steps == 2000 and args.detail_steps == 400 and args.detail_batch == 2


def add_note_labels(ps):
    from opensv_train.data import Note, Phone, Utterance, make_phrases
    for i, p in enumerate(ps):
        times = np.arange(120) * .005
        audio = (.1 * np.sin(2 * np.pi * 220 * np.arange(28800) / 48000)).astype(np.float32)
        phones = [Phone('english', 'sil', 0, .1, 0), Phone('english', 'hh', .1, .16, 1),
                  Phone('english', 'aa', .16, .5, 1), Phone('english', 'sil', .5, .6, 2)]
        notes = [Note(0, .1, None, word=0), Note(.1, .5, 57, word=1), Note(.5, .6, None, word=2)]
        utterance = Utterance(p.utterance.name, audio, phones, notes, times,
                              np.where((times >= .16) & (times < .5), 220., 0.))
        ps[i], = make_phrases(utterance)
        assert ps[i].syllables and ps[i].pitch_example()[3].any()


def test_two_pass_trains_prosody_then_preserves_it(tmp_path, voice_path, monkeypatch):
    args, ps, _ = setup(tmp_path, voice_path, monkeypatch)
    add_note_labels(ps)
    args.models = 'acoustic,duration,pitch'
    stages, updates = [], {}
    trainer = cli.Trainer
    class ObservedTrainer(trainer):
        def __init__(self, voice, train, validation, config, on_checkpoint=None, **kwargs):
            stages.append(config.models)
            def checkpoint(state):
                on_checkpoint(state)
                if not config.feature_level:
                    for role in ('duration', 'pitch'):
                        updates[role] = any(not torch.equal(old, new) for old, new in
                                            zip(self.before[role], state['weights'][role]))
            super().__init__(voice, train, validation, config, on_checkpoint=checkpoint, **kwargs)
            self.before = {role: self._snapshot(group) for role, group in self.groups.items()}
    monkeypatch.setattr(cli, 'Trainer', ObservedTrainer)
    result = cli.finetune(args)
    assert stages == [('acoustic', 'duration', 'pitch'), ('acoustic',)]
    assert updates == dict(duration=True, pitch=True)
    expected = workflow._prosody_signature(result['initial'])
    for role in ('best', 'detail'):
        assert workflow._prosody_signature(result[role]) == expected
    checkpoint = torch.load(Path(args.run)/'initial/state.pt', weights_only=False)
    assert set(checkpoint['best']) == {'acoustic', 'duration', 'pitch'}
    args.resume = True
    cli.finetune(args)
    assert len(stages) == 2
    # Raw note/word labels are part of resume identity, even with identical audio/F0.
    ps[0].utterance.notes[1].slur = True
    with pytest.raises(ValueError, match='dataset or training settings changed'):
        cli.finetune(args)


@pytest.mark.parametrize('role', ['duration', 'pitch'])
def test_two_pass_rejects_missing_prosody_labels_before_creating_run(tmp_path, voice_path, monkeypatch, role):
    args, ps, _ = setup(tmp_path, voice_path, monkeypatch)
    args.models = 'acoustic,' + role
    with pytest.raises(ValueError, match='usable note labels'):
        cli.finetune(args)
    assert not Path(args.run).exists() and not Path(args.output).exists()
    add_note_labels(ps)
    train, held = workflow.split_recordings(ps, args.validation, args.seed)
    if role == 'duration':
        held[0].syllables = None
    else:
        held[0].utterance.train_pitch = False
    with pytest.raises(ValueError, match='held-out recordings'):
        cli.finetune(args)
    assert not Path(args.run).exists()
