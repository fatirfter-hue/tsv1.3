from __future__ import annotations

import argparse
import json
from collections import Counter
import os
import random
import sys
from pathlib import Path

import numpy as np
import soundfile
import torch

from .acoustic import TimedPhoneme
from .calibration import fit_input_ranges
from .confirmation import confirm_not_paid
from .data import LANGUAGE_CODES, SAMPLE_RATE, load_dataset, make_phrases, read_phoneme_map, split, split_recordings
from .train import MODELS, TrainConfig, Trainer, apply_gain, level_gain, mode_levels, mode_weights
from .voice import ROLES, Voice

# Default VR model path (shipped with TrainSV)
DEFAULT_VR_CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "vr" / "model.pt"

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def finetune(arguments) -> dict | None:
    if arguments.two_pass:
        from .two_pass import run_two_pass
        return run_two_pass(arguments, finetune, evaluate)
    if arguments.spectral_detail and (not arguments.feature_level or arguments.speaker):
        raise SystemExit('--spectral-detail needs --clean-features and one --data dataset')
    if arguments.flat and not arguments.capture_only:
        if arguments.flat_max_phrases < 1 or arguments.flat_timeout <= 0 or not 0 <= arguments.flat_seed <= 0xffffffff:
            raise SystemExit('Flat comparison needs a positive phrase count/timeout and a noise seed from 0 to 4294967295')
        if arguments.speaker:
            raise SystemExit('Automatic Flat comparison takes one dataset; use evaluate --flat separately for each exported speaker')
        if not arguments.flat_out and not arguments.run:
            raise SystemExit('Automatic Flat comparison needs --run or --flat-out')
    if arguments.feature_level:
        if not arguments.run:
            raise SystemExit('--clean-features needs a --run folder for saved captures and resume')
        source = Path(arguments.voice).expanduser().resolve()
        destination = Path(arguments.output).expanduser().resolve()
        if destination == source or (source.name.startswith('info.') and destination == source.parent):
            raise SystemExit('Choose a separate output voice for clean-feature training')
    elif arguments.capture_only or arguments.capture_cache:
        raise SystemExit('--capture-only and --capture-cache need --clean-features')
    voice = Voice.load(arguments.voice)
    if arguments.vendor is not None and voice.files.info is None:
        raise ValueError('--vendor needs an info.<version>.nofs starting voice')
    if arguments.flat and not arguments.capture_only:
        from .flat_compare import check_setup
        check_setup(arguments.flat, arguments.flat_library, [voice], arguments.flat_out or Path(arguments.run)/'flat_comparison')
    models = tuple(arguments.models.split(","))
    if unknown := set(models) - set(MODELS):
        raise SystemExit(f"unknown models: {', '.join(sorted(unknown))}")
    if bool(arguments.data) == bool(arguments.speaker):
        raise SystemExit("give --data for one voice, or --speaker for each of several")
    if arguments.speaker and (arguments.vocal_modes is not None or arguments.name):
        raise SystemExit("with --speaker, each speaker is named by its NAME and its vocal modes are its dataset's styles")
    phoneme_map = read_phoneme_map(arguments.phoneme_map)
    speakers = {}
    for spec in arguments.speaker:
        name, _, location = spec.partition("=")
        data, _, start = location.partition("@")
        if not name or not data or name in speakers:
            raise SystemExit(f"--speaker {spec!r}: expected a new NAME=DATASET or NAME=DATASET@START_VOICE")
        speakers[name] = (data, start or None)
    utterances_of = {}
    for name, (data, _) in speakers.items() or [(None, (arguments.data, None))]:
        utterances_of[name] = load_dataset(data, arguments.language, phoneme_map, f0_method=f0_method(arguments),
                                         rap=arguments.rap, skip_pitch_modes=tuple(mode for mode in arguments.skip_pitch_modes.split(",") if mode))
        for utterance in utterances_of[name]:
            utterance.speaker = name
    phrases_of = {name: [phrase for utterance in utterances for phrase in make_phrases(utterance)] for name, utterances in utterances_of.items()}
    styles_of = {name: sorted({utterance.style for utterance in utterances} - {None}) for name, utterances in utterances_of.items()}
    phrases = [phrase for group in phrases_of.values() for phrase in group]
    for name, group in phrases_of.items():
        print(f"{name + ': ' if name else ''}{len(utterances_of[name])} utterances, {len(group)} phrases, {sum(p.frames for p in group) * 0.005 / 60:.1f} min"
              + (f", vocal modes {', '.join(styles_of[name])}" if name and styles_of[name] else ""))
    problems = [phrase.problem for phrase in phrases if phrase.problem]
    if problems and set(models) & {"duration", "pitch"}:
        print(f"{len(problems)} phrases lack usable notes and train the acoustic model only; first: {problems[0]}")
    _check_phonemes(voice, phrases)
    if speakers:
        for name, (_, start) in speakers.items():
            languages = Counter(phone.language for utterance in utterances_of[name] for phone in utterance.phones if not phone.silent and phone.symbol != "br")
            voice.add_speaker(name, start, styles_of[name], languages.most_common(1)[0][0])
    else:
        if arguments.vocal_modes is not None:
            voice.set_vocal_modes([name for name in arguments.vocal_modes.split(",") if name])
        if unknown := set(styles_of[None]) - set(voice.acoustic.vocal_modes):
            raise SystemExit(f"dataset styles that are not vocal modes of the voice (add them with --vocal-modes): {', '.join(sorted(unknown))}")
    train, validation = [], []
    for name, group in phrases_of.items():
        held = (split_recordings if arguments.feature_level or getattr(arguments, '_recording_split', False) else split)(group, arguments.validation, arguments.seed)
        train += held[0]
        validation += held[1]
        print(f"{name + ': ' if name else ''}{len(held[0])} phrases train, {len(held[1])} held out")
    if arguments.flat and not arguments.capture_only:
        selected = _flat_phrases(validation, arguments.flat_max_phrases)
        if not selected:
            raise SystemExit('Automatic Flat comparison needs held-out phrases; choose a nonzero validation split')
        if any(not 1 <= phrase.frames <= 4096 for phrase in selected):
            raise SystemExit('Direct Flat comparison needs phrases of at most 20.48 seconds; split longer phrases at silences first')
    if arguments.pitch_transpose:
        from .data import transposed

        shifts = [int(value) for value in arguments.pitch_transpose.split(",")]
        train += transposed(train, shifts)
        validation += transposed(validation, shifts)
        print(f"pitch training also sees every phrase with notes transposed by {', '.join(f'{s:+d}' for s in shifts)} semitones")
    device = torch.device(arguments.device)
    run = Path(arguments.run) if arguments.run else None
    resume = None
    if arguments.resume:
        if run is None:
            raise SystemExit("--resume continues the state.pt of a --run directory")
        if (run / "state.pt").exists():
            resume = torch.load(run / "state.pt", map_location=device, weights_only=False)
            if (resume["models"], resume["params"]) != (list(models), arguments.params):
                raise SystemExit(f"{run / 'state.pt'} trained --models {','.join(resume['models'])} --params {resume['params']}; resume with the same")
            if resume.get('feature_level', False) != arguments.feature_level:
                raise SystemExit('Resume with the same training method, or choose a new --run folder')
            if not arguments.feature_level and resume.get('audio_objective','legacy') != arguments.audio_objective:
                raise SystemExit('Audio objective changed; use a new --run folder, or --audio-objective legacy for an older run')
            if resume.get('use_adversarial',False) != arguments.adversarial:
                raise SystemExit('Resume with the same adversarial setting, or choose a new --run folder')
            if resume.get('spectral_detail', False) != arguments.spectral_detail:
                raise SystemExit('Resume with the same spectral-detail setting, or choose a new --run folder')
            if resume.get('modulation_weight',0.) != arguments.modulation_weight:
                raise SystemExit('Resume with the same pulse-matching weight, or choose a new --run folder')
    voice.to(device)
    if not arguments.keep_level:
        reference = Voice.load(arguments.level_reference).to(device) if arguments.level_reference else None
        for name, group in phrases_of.items():
            if arguments.gain is not None:
                gain, source = arguments.gain, "given"
            elif reference is not None:
                gain, source = level_gain(reference, group, device), "reference voice"
            else:
                gain, source = level_gain(voice, group, device), "starting voice"
            apply_gain(group, gain)
            print(f"{name + ': ' if name else ''}recordings scaled by {gain:.3f} ({source})")
    config = TrainConfig(
        models=models, params=arguments.params, steps=arguments.steps, learning_rate=arguments.lr, anchor=arguments.anchor,
        evaluate_every=arguments.evaluate_every, seed=arguments.seed, device=arguments.device, rap_languages=voice.files.rap_languages, batch=arguments.batch,
        consonant_weight=arguments.consonant_weight, speaker_balance=arguments.speaker_balance, warmup=arguments.warmup, lr_end=arguments.lr_end, log_every=arguments.log_every,
        segment_frames=arguments.segment_frames,
        feature_audio_weight=(0. if arguments.spectral_detail else 1.) if arguments.feature_audio_weight is None else arguments.feature_audio_weight,
        feature_guide_weight=arguments.feature_guide_weight,
        audio_objective=arguments.audio_objective,
        modulation_weight=arguments.modulation_weight,
        use_variance_features=arguments.variance_features,
        hnsep_algorithm=arguments.hnsep,
        hnsep_model_path=arguments.hnsep_ckpt or (str(DEFAULT_VR_CKPT) if arguments.hnsep == "vr" and DEFAULT_VR_CKPT.exists() else None),
        use_energy=not arguments.no_energy,
        use_breathiness=not arguments.no_breathiness,
        use_voicing=not arguments.no_voicing,
        use_tension=not arguments.no_tension,
        use_adversarial=arguments.adversarial,
        adversarial_weight=arguments.adversarial_weight,
        adversarial_warmup=arguments.adversarial_warmup,
        spectral_detail=arguments.spectral_detail,
        feature_adversarial_weight=arguments.feature_adversarial_weight,
        feature_matching_weight=arguments.feature_matching_weight,
        feature_critic_warmup=arguments.feature_critic_warmup,
        use_formant_loss=arguments.formant_loss,
        formant_weight=arguments.formant_weight,
        use_harmonic_loss=arguments.harmonic_loss,
        harmonic_weight=arguments.harmonic_weight,
        use_harmonic_consistency=arguments.harmonic_consistency,
        harmonic_consistency_weight=arguments.harmonic_consistency_weight,
        seconds=arguments.seconds,
        dropout_aperiodic=arguments.dropout_aperiodic,
        noise_augmentation=arguments.noise_aug,
        feature_level=arguments.feature_level,
        fixed_noise=arguments.feature_level and not arguments.spectral_detail,
        capture_cache=(arguments.capture_cache or str(run / 'captures')) if arguments.feature_level else None,
        capture_iterations=arguments.capture_iterations,
        capture_learning_rate=arguments.capture_lr,
        capture_only=arguments.capture_only,
        optimizer=arguments.optimizer,
        voicing_weight=arguments.voicing_weight,
    )
    if arguments.feature_level:
        from .clean_workflow import prepare_run
        prepare_run(run, voice, train, validation, config, arguments.output, arguments.name, vendor=arguments.vendor)
        print('Clean-feature workflow: capture first, then train the acoustic model with the vocoder fixed.', flush=True)
    calibration = {name: random.Random(arguments.seed).sample(group, min(40, len(group))) for name, group in phrases_of.items()}
    if arguments.pitch_transpose:
        calibration = {name: group + transposed(group, shifts) for name, group in calibration.items()}
    output = Path(arguments.output).expanduser()
    models_root = (output.parent if speakers else output.parent.parent) / "models"
    preexisting = set(models_root.glob("*/*.dnni"))
    previous: set[Path] = set()
    saved_voices = {}
    detail_voices = {}

    def save(step=None, version=None, detail=False):
        nonlocal previous
        # Native coefficient quantization is included during clean-feature training.
        # Changing its ranges at export would change the function just learned.
        ranges = []
        if not arguments.feature_level:
            roles = set(models) & {'duration', 'pitch'} if getattr(arguments, '_preserve_input_ranges', False) else None
            if roles is None or roles:
                ranges = fit_input_ranges(voice, [phrase for group in calibration.values() for phrase in group], device, roles=roles)
        for report in ranges:
            print(f"widened a {report.role} {report.node_type} input range to ±{report.limit:g} (peak {report.peak:.3g})")
        current = set()
        for name in phrases_of:
            voice.use(name)
            if styles_of[name] and voice.files.info is not None:
                voice.files.info.mode_extras = mode_levels(voice, calibration[name], device)
            destination = output / name if name else output
            display_name = name or arguments.name
            if detail:
                from .clean_workflow import detail_output_path
                destination = detail_output_path(destination, voice.files.info is not None)
                display_name = (display_name or voice.files.metadata.get('.name', 'Voice')) + ' Detail'
            saved = voice.save(destination, name=display_name, version=version or arguments.version, vendor=arguments.vendor)
            (detail_voices if detail else saved_voices)[name] = saved
            if voice.files.info is not None:
                document = json.loads(saved.read_text("utf-8"))
                current |= {models_root / kind / f"{document[kind]}.dnni" for kind in ("duration", "f0", "acoustic", "vocoder")}
            print(f"{'Detail candidate saved:' if detail else 'saved'} {saved}" + ("" if step is None else f" (step {step})"), flush=True)
        if current:
            for path in previous - current - preexisting - _referenced_models(models_root):
                path.unlink(missing_ok=True)
            previous = current

    def on_final(step):
        if arguments.final_version:
            save(step, arguments.final_version)
        if arguments.spectral_detail:
            save(step, detail=True)
    journal = on_checkpoint = log_file = None
    if run is not None:
        run.mkdir(parents=True, exist_ok=True)
        log_file = (run / "log.jsonl").open("a")

        def journal(record):
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            from .clean_workflow import atomic_json
            atomic_json(run / 'status.json', {'stage': 'training', **record})

        def on_checkpoint(state):
            torch.save({"models": list(models), "params": arguments.params, 'feature_level': arguments.feature_level,
                        'audio_objective':arguments.audio_objective,'use_adversarial':arguments.adversarial,
                        'spectral_detail':arguments.spectral_detail,
                        'modulation_weight':arguments.modulation_weight, **state}, run / "state.pt.tmp")
            os.replace(run / "state.pt.tmp", run / "state.pt")

    trainer = Trainer(voice, train, validation, config, on_best=save if arguments.save_best else None, on_final=on_final, journal=journal, on_checkpoint=on_checkpoint)
    try:
        history = trainer.run(resume)
    finally:
        if log_file is not None:
            log_file.close()
    if arguments.capture_only:
        return
    save()
    if detail_voices:
        print(f'Detail candidate saved: {detail_voices[None]}', flush=True)
        print('The detail candidate is the last training step; the main voice has the best recording-match score. Compare both by listening.', flush=True)
    if run is not None:
        from .clean_workflow import atomic_json
        atomic_json(run / 'status.json', dict(stage='complete', output=str(output.resolve())))
    if arguments.history:
        Path(arguments.history).write_text(json.dumps(history, indent=2))
    if arguments.flat:
        # The comparison reloads frozen exports. Release training weights,
        # optimizer state and checkpoints before loading its reference voices.
        voice.cpu()
        if not arguments.keep_level and reference is not None:
            reference.cpu()
        del trainer
        resume = None
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        flat_output = arguments.flat_out or str(run/'flat_comparison')
        flat_arguments = argparse.Namespace(voice=[arguments.voice, str(saved_voices[None]), *[str(p) for p in detail_voices.values()]], data=arguments.data,
            language=arguments.language, phoneme_map=arguments.phoneme_map, validation=arguments.validation, seed=arguments.seed,
            device=arguments.device, split_run=str(run) if arguments.feature_level else None, out=flat_output,
            max_phrases=arguments.flat_max_phrases, praat=arguments.praat, models='acoustic', flat=arguments.flat,
            flat_library=arguments.flat_library, flat_timeout=arguments.flat_timeout, flat_seed=arguments.flat_seed)
        try:
            if run is not None:
                atomic_json(run/'status.json', dict(stage='comparing', output=str(output.resolve()), comparison=flat_output))
            evaluate(flat_arguments)
        except BaseException as error:
            if run is not None:
                atomic_json(run/'status.json', dict(stage='comparison_failed', output=str(output.resolve()), error=str(error)))
            print(f'Training export is saved at {saved_voices[None]}; resume the comparison with evaluate --flat.', flush=True)
            raise
        if run is not None:
            atomic_json(run/'status.json', dict(stage='complete', output=str(output.resolve()), comparison=flat_output))
    return dict(voices={name: str(path) for name, path in saved_voices.items()},
                detail_voices={name: str(path) for name, path in detail_voices.items()}, history=history)


def _referenced_models(models_root: Path) -> set[Path]:
    referenced = set()
    for info in (models_root.parent / "databases").glob("*/info.*.nofs"):
        try:
            document = json.loads(info.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        for kind in ("duration", "f0", "acoustic", "vocoder"):
            if isinstance(document.get(kind), str):
                referenced.add(models_root / kind / f"{document[kind]}.dnni")
    return referenced


def _check_phonemes(voice: Voice, phrases) -> None:
    missing = set()
    for phrase in phrases:
        for phone in phrase.phones:
            try:
                voice.acoustic.phoneme_indices([TimedPhoneme(phone.language, phone.symbol, 1)])
            except ValueError:
                missing.add(f"{phone.language}/{phone.symbol}")
    if missing:
        raise SystemExit(f"phonemes not in the voice's phone sets (map them with --phoneme-map): {', '.join(sorted(missing))}")


def import_lab(arguments) -> None:
    from .data import corpus_recordings, import_labels, lab_recordings

    if arguments.corpus:
        recordings = corpus_recordings(arguments.corpus)
    elif arguments.labs and arguments.wavs:
        recordings = lab_recordings(arguments.labs, arguments.wavs)
    else:
        raise SystemExit("give --corpus, or --labs and --wavs")
    if arguments.songs:
        by_name = {recording[0]: recording for recording in recordings}
        names = arguments.songs.split(",")
        if missing := [name for name in names if name not in by_name]:
            raise SystemExit(f"no .lab with a matching .wav for: {', '.join(missing)}")
        recordings = [by_name[name] for name in names]
    mapping = dict(pair.split("=", 1) for pair in arguments.map)
    vowels = None
    if arguments.voice:
        from .common import find_language
        from .data import folder_style_language

        phone_sets = Voice.load(arguments.voice).acoustic.phone_sets
        prefixes = {symbol.split("/", 1)[0] for _, _, entries, _ in recordings for _, _, symbol in entries if "/" in symbol}
        languages = {arguments.language} | {folder_style_language(recording[3])[1] for recording in recordings if recording[3]} - {None}
        languages |= {LANGUAGE_CODES.get(prefix, prefix) for prefix in prefixes}
        vowels = {}
        for language in languages:
            phone_set = phone_sets[find_language(phone_sets, language)]
            vowels[language] = {s for s, c in zip(phone_set.symbols, phone_set.categories) if c in ("vowel", "diphthong")}
        vowels[None] = vowels[arguments.language] | {f"{prefix}/{symbol}" for prefix in prefixes for symbol in vowels[LANGUAGE_CODES.get(prefix, prefix)]}
    for line in import_labels(recordings, arguments.output, mapping, vowels):
        print(line)


def convert_dict(arguments) -> None:
    from .common import find_language
    from .data import convert_dictionary, read_dictionary

    phone_sets = Voice.load(arguments.voice).acoustic.phone_sets
    phone_set = phone_sets[find_language(phone_sets, arguments.language)]
    nuclei = {s for s, c in zip(phone_set.symbols, phone_set.categories) if c in ("vowel", "diphthong")}
    count, unknown = convert_dictionary(arguments.data, arguments.output, read_dictionary(arguments.source_dict), read_dictionary(arguments.target_dict), nuclei, arguments.coda_share)
    print(f"converted {count} utterances")
    if unknown:
        print("left unconverted:", ", ".join(f"{phone}×{n}" for phone, n in sorted(unknown.items(), key=lambda item: -item[1])))


def _flat_phrases(phrases, limit):
    """Select across recordings and pitch without looking at synthesis scores."""
    representatives = {}
    for phrase in phrases:
        key = (phrase.utterance.speaker, phrase.utterance.name)
        if key not in representatives or phrase.frames > representatives[key].frames:
            representatives[key] = phrase
    def pitch(phrase):
        hz, voiced = phrase.frame_f0()
        return float(np.median(hz[voiced] if voiced.any() else hz))
    ranked = sorted(representatives.values(), key=pitch)
    if not ranked: return []
    count = min(limit,len(ranked))
    indices = [len(ranked)//2] if count==1 else np.floor(np.linspace(0,len(ranked)-1,count)+.5).astype(int).tolist()
    selected = [ranked[index] for index in indices]
    selected_ids = {id(phrase) for phrase in selected}
    selected.extend(phrase for phrase in phrases if id(phrase) not in selected_ids)
    return selected[:limit]


def evaluate(arguments) -> None:
    if arguments.flat:
        if not arguments.out:
            raise SystemExit('Direct Flat comparison needs --out to save recordings, renders and measurements')
        if arguments.max_phrases < 1 or arguments.flat_timeout <= 0 or not 0 <= arguments.flat_seed <= 0xffffffff:
            raise SystemExit('Flat comparison needs a positive phrase count/timeout and a noise seed from 0 to 4294967295')
        from .flat_compare import compare
        phrases = [phrase for utterance in load_dataset(arguments.data, arguments.language, read_phoneme_map(arguments.phoneme_map), f0_method=f0_method(arguments)) for phrase in make_phrases(utterance)]
        if arguments.split_run:
            from .clean_workflow import validation_from_run
            validation = validation_from_run(phrases, arguments.split_run)
        else:
            _, validation = split(phrases, arguments.validation, arguments.seed)
        compare(arguments.voice, _flat_phrases(validation,arguments.max_phrases), arguments.out, flat=arguments.flat, library=arguments.flat_library,
                device=arguments.device, seed=arguments.flat_seed, timeout=arguments.flat_timeout, split_run=arguments.split_run)
        return
    device = torch.device(arguments.device)
    output = Path(arguments.out) if arguments.out else None
    report = {}
    for index, path in enumerate(arguments.voice):
        voice = Voice.load(path).to(device)
        phrases = [phrase for utterance in load_dataset(arguments.data, arguments.language, read_phoneme_map(arguments.phoneme_map), f0_method=f0_method(arguments)) for phrase in make_phrases(utterance)]
        if arguments.split_run:
            from .clean_workflow import validation_from_run
            validation = validation_from_run(phrases, arguments.split_run)
        else:
            _, validation = split(phrases, arguments.validation, arguments.seed)
        gain = level_gain(voice, phrases, device)
        apply_gain(phrases, gain)
        config = TrainConfig(models=tuple(arguments.models.split(",")), device=arguments.device, rap_languages=voice.files.rap_languages, fixed_noise=True)
        metrics = Trainer(voice, [], validation, config, log=lambda message: None).evaluate()
        name = voice.files.metadata.get(".name", path)
        print(f"{name} (gain {gain:.3f}): " + " ".join(f"{key}={value:.4f}" for key, value in sorted(metrics.items())))
        if output is not None:
            label = f"{index}_{name}"
            report[label] = {"voice": str(path), "gain": gain, **metrics}
            for phrase in validation[:arguments.max_phrases]:
                directory = output / f"{phrase.utterance.name}_{phrase.start:.2f}"
                directory.mkdir(parents=True, exist_ok=True)
                soundfile.write(str(directory / "recording.wav"), phrase.audio() / gain, SAMPLE_RATE, subtype='FLOAT')
                soundfile.write(str(directory / f"{label}.wav"), _render(voice, phrase, device) / gain, SAMPLE_RATE, subtype='FLOAT')
    if output is not None:
        (output / "metrics.json").write_text(json.dumps(report, indent=2))
        print(f"wrote {output}")


def _render(voice: Voice, phrase, device: torch.device):
    hz, _ = phrase.frame_f0()
    with torch.no_grad():
        log_f0 = torch.from_numpy(np.log(hz).astype(np.float32)).to(device)
        frames = voice.acoustic(phrase.timed_phonemes(), log_f0, seed=5489, mode_weights=mode_weights(voice.acoustic, phrase.utterance.style)).frames
        return voice.vocoder(frames, deterministic_noise=True).samples.cpu().numpy()


def pitch_search(arguments) -> None:
    from .pitch_search import apply, library_pitch, search

    voice = Voice.load(arguments.voice)
    library = Path(arguments.library) if arguments.library else Path(arguments.voice).expanduser().resolve().parent.parent.parent
    phrases = [phrase for utterance in load_dataset(arguments.data, arguments.language, read_phoneme_map(arguments.phoneme_map), f0_method=f0_method(arguments)) for phrase in make_phrases(utterance) if phrase.syllables]
    if not phrases:
        raise SystemExit("no phrases with notes: pitch-search needs ph_num and note_seq in the dataset")
    sources, vectors = library_pitch(library)
    print(f"{len(sources)} pitch models and {len(vectors)} pitch embeddings in {library}")
    ranked = search(voice, sources, vectors, phrases, torch.device(arguments.device), arguments.screen_phrases, arguments.keep, arguments.phrases)
    for rank, candidate in enumerate(ranked[:arguments.show], 1):
        scores = candidate.scores
        print(f"{rank:3d}. pitch={scores['pitch']:.4f} melody={scores['pitch_melody']:.4f} motion={scores['pitch_motion']:.3f}  model: {candidate.source.label}  embedding: {candidate.vector_label}")
    if arguments.report:
        Path(arguments.report).write_text(json.dumps([{"model": c.source.label, "model_file": str(c.source.path) if c.source.path else None, "embedding": c.vector_label, **c.scores} for c in ranked], indent=2, ensure_ascii=False), "utf-8")
    apply(voice, ranked[0])
    print(f"saved {voice.save(arguments.output, name=arguments.name, version=arguments.version)}")


def synthesize_dataset(arguments) -> None:
    from .synthetic import render_dataset

    render_dataset(Voice.load(arguments.voice), arguments.output, arguments.phrases, arguments.language, arguments.seed, arguments.notes)


def package(arguments) -> None:
    from .nofs import is_info_voice
    from .sfpk import write_sfpk

    if not is_info_voice(arguments.voice):
        raise SystemExit("package takes an info.<version>.nofs voice; voice.nofs voices are not installable as .sfpk")
    keep = [name for name in arguments.vocal_modes.split(",") if name]
    translations = dict(pair.split("=", 1) for pair in arguments.translation)
    stripped = write_sfpk(Path(arguments.voice), Path(arguments.output), keep, arguments.profile, arguments.background, translations, arguments.name, arguments.vendor)
    if stripped:
        print(f"stripped vocal modes: {', '.join(stripped)}")
    print(f"wrote {arguments.output}")


def inspect(arguments) -> None:
    voice = Voice.load(arguments.voice)
    files = voice.files
    print(f"{files.metadata.get('.name', '?')} ({'info voice' if files.info else 'voice.nofs'}) vocal modes: {', '.join(files.vocal_modes) or '-'}")
    for role in ROLES:
        model = voice.models[role]
        count = sum(parameter.numel() for parameter in model.parameters())
        print(f"  {role:9s} DNNI v{files.models[role].version} {count / 1e6:6.2f}M parameters")
    for phone_set in voice.acoustic.phone_sets:
        print(f"  {phone_set.name}: {' '.join(phone_set.symbols)}")


def add_language(arguments) -> None:
    from .languages import expand_language, load_specification
    from .voice import load_voice

    output = Path(arguments.output).expanduser().resolve()
    source = Path(arguments.voice).expanduser().resolve()
    if output == source or (source.parent == output and source.name.startswith("info.")):
        raise SystemExit("write the expanded voice to a separate output location")
    files, report = expand_language(load_voice(source), load_specification(arguments.spec))
    report["source"] = str(source)
    path = Voice(files).save(output, name=arguments.name, version=arguments.version)
    report["output"] = str(path.resolve())
    Path(str(path) + ".language.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}; initialization hashes: {path}.language.json")


def webui(arguments) -> None:
    from .webui import serve

    serve(arguments.host, arguments.port, not arguments.no_browser)


def add_flat_arguments(command, *, training=False):
    command.add_argument('--flat', nargs='?', const='auto', metavar='INSTALLATION', help='compare using actual Flat in a separate instance (optional installation folder or synthv-flat.exe; default auto-detect). With finetune, run after export.')
    command.add_argument('--flat-library', help='Flat library containing databases/ and models/; default auto-detect from Documents or the source voice')
    command.add_argument('--flat-timeout', type=int, default=120, help='seconds to wait for Flat startup and voice loading (default 120)')
    command.add_argument('--flat-seed', type=int, default=5489, help='fixed acoustic noise seed for both voices (default 5489; distinct from the dataset split seed)')
    if training:
        command.add_argument('--flat-out', help='comparison folder after training (default --run/flat_comparison)')
        command.add_argument('--flat-max-phrases', type=int, default=4, help='held-out phrases to compare through Flat after training (default 4)')


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trainsv")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("finetune", help="finetune a voice on a DiffSinger-style dataset")
    command.add_argument("--voice", required=True, help="voice.nofs or info.<version>.nofs")
    command.add_argument("--data", help="directory with wavs/ and transcriptions.csv")
    command.add_argument("--speaker", action="append", default=[], metavar="NAME=DATASET[@VOICE]",
                         help="train several voices at once on shared models (repeat per voice): NAME's dataset, starting from VOICE's speaker vectors (default the base voice's); --output is then a databases/ directory")
    command.add_argument("--pitch-transpose", help="comma-separated semitone shifts, e.g. -12,-6,6,12: the pitch model also trains (and is validated) on every phrase with its notes and pitch curve moved by each shift, to cover notes outside the singer's range")
    command.add_argument("--rap", action="store_true", help="treat every recording as rap for pitch training (a rap column in transcriptions.csv marks single recordings)")
    command.add_argument("--skip-pitch-modes", default="", help="comma-separated vocal modes whose recordings are left out of pitch training (a pitch column set to skip in transcriptions.csv does the same per recording)")
    command.add_argument("--speaker-balance", type=float, default=0.5, help="with --speaker, how often each speaker is drawn: its data's length to this power (0 every speaker equally, 1 by length)")
    command.add_argument("--output", required=True, help="voice.nofs path, or databases/<name>/ directory for info voices (databases/ with --speaker)")
    command.add_argument("--language", required=True, type=language_name, help="default phoneme language, e.g. japanese or ja")
    command.add_argument("--models", default="acoustic", help=f"comma-separated subset of {','.join(MODELS)}")
    command.add_argument("--params", choices=("all", "embeddings"), default="all", help="train every weight, or only the per-voice speaker/style/vocal-mode vectors")
    command.add_argument("--vocal-modes", help="comma-separated vocal modes of the finetuned voice (info voices): existing ones are kept, new ones start from the default style, others are dropped")
    command.add_argument("--steps", type=int, default=2000)
    command.add_argument("--seconds", type=int, help="Train for this many seconds instead of --steps (time-based training from OpenSV 0.2.0)")
    command.add_argument("--lr", type=float, help="starting learning rate (default 1e-5 for sound-guided clean features, 1.5e-4 for audio, 2e-5 for vocoder, 3e-3 for embeddings)")
    command.add_argument('--optimizer', choices=('auto', 'adam', 'sgd'), default='auto', help='auto uses Adam for clean features and SGD for audio training')
    command.add_argument("--warmup", type=int, default=0, help="steps of linear learning-rate warmup")
    command.add_argument("--lr-end", type=float, help="learning rate the cosine decay reaches at the last step (default a tenth of --lr under --params all, constant for embeddings)")
    command.add_argument("--anchor", type=float, default=1.0, help="L2 pull towards the original weights")
    command.add_argument("--batch", type=int, default=1, help="phrases (audio: windows) averaged per step")
    command.add_argument("--consonant-weight", type=float, default=1.0, help="weight of consonant frames with --audio-objective legacy (held-out scores stay unweighted)")
    command.add_argument("--segment-frames", type=int, default=160, help="number of frames per training segment (160 = 0.8s, 320 = 1.6s). Longer segments give more harmonic context")
    command.add_argument("--voicing-weight", type=float, default=0.1, help="weight of the voicing loss term (harmonic vs. noise structure). Try 0.2-0.3 if the result is still buzzy")
    command.add_argument("--validation", type=float, default=0.1, help="phrases held out: a fraction, or a count when 1 or more")
    command.add_argument("--evaluate-every", "--val-every", type=int, default=250)
    command.add_argument("--log-every", type=int, default=25)
    command.add_argument("--phoneme-map", help="JSON object mapping dataset phonemes to the voice's phonemes")
    command.add_argument("--keep-level", action="store_true", help="do not rescale the recordings to the base voice's level")
    command.add_argument("--level-reference", help="match the recordings' level to this voice instead of the starting one; use the stock base when continuing from a finetune, so the level cannot drift")
    command.add_argument("--gain", type=float, help="scale the recordings by this factor instead of measuring it")
    command.add_argument("--device", default=DEFAULT_DEVICE, help=f"default {DEFAULT_DEVICE}")
    command.add_argument("--name", help="singer name for the finetuned voice")
    command.add_argument("--vendor", help="vendor written to every exported info voice, including both training passes (default keep the original unless renamed; a renamed voice gets none)")
    command.add_argument("--version", help="version for info voices (the info.<version>.nofs suffix)")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--history", help="write validation metrics to this JSON file")
    command.add_argument("--run", help="run directory: log.jsonl of every logged step and validation, and state.pt saved at each validation for --resume")
    command.add_argument("--resume", action="store_true", help="continue from the --run directory's state.pt (starts afresh without one)")
    command.add_argument("--save-best", action="store_true", help="also save the voice whenever the held-out score improves")
    command.add_argument("--final-version", help="also save the last step's weights, unselected, as this version")
    command.add_argument("--praat", action="store_true", help="Use Praat? Extract F0 with Praat instead of RMVPE pitch (RMVPE's pitch keeps Praat's voiced/unvoiced decisions either way)")
    command.add_argument("--variance-features", action="store_true", help="Use DiffSinger-style variance feature extraction (breathiness, voicing, tension) to reduce buzziness")
    command.add_argument("--hnsep", choices=("world", "vr"), default="vr", help="Harmonic separator algorithm: 'world' (Pyworld, fast) or 'vr' (neural, higher quality)")
    command.add_argument("--hnsep-ckpt", help="Path to VR model checkpoint (required if --hnsep vr)")
    command.add_argument("--no-energy", action="store_true", help="Disable energy feature extraction")
    command.add_argument("--no-breathiness", action="store_true", help="Disable breathiness feature extraction")
    command.add_argument("--no-voicing", action="store_true", help="Disable voicing feature extraction")
    command.add_argument("--no-tension", action="store_true", help="Disable tension feature extraction")
    command.add_argument("--dropout-aperiodic", type=float, default=0.0, help="Dropout on aperiodic (high-freq/unvoiced) components during training (0.0-0.3). From Robust MelGAN paper")
    command.add_argument("--noise-aug", type=float, default=0.0, help="Add Gaussian noise to target audio during training (0.0-0.05). Prevents overfitting")
    command.add_argument("--adversarial", action="store_true", help="Enable adversarial training: a discriminator penalizes unnatural sounds like buzziness")
    command.add_argument("--adversarial-weight", type=float, default=0.1, help="Weight of the adversarial loss term")
    command.add_argument('--adversarial-warmup',type=int,default=100,help='prepare the sound-quality critic before voice updates (default 100 steps)')
    command.add_argument('--modulation-weight',type=float,default=0.,help="match upper-band pulsing at the recording's pitch rate (experimental; try 1)")
    command.add_argument("--formant-loss", action="store_true", help="Enable formant-preserving loss: penalizes formant smearing that causes buzziness")
    command.add_argument("--formant-weight", type=float, default=1.0, help="Weight of the formant loss term")
    command.add_argument("--harmonic-loss", action="store_true", help="Enable harmonic-to-noise loss: uses harmonic separator to penalize buzziness")
    command.add_argument("--harmonic-weight", type=float, default=1.0, help="Weight of the harmonic-to-noise loss term")
    command.add_argument("--harmonic-consistency", action="store_true", help="Enable harmonic consistency loss: penalizes harmonic structure mismatch")
    command.add_argument("--harmonic-consistency-weight", type=float, default=1.0, help="Weight of the harmonic consistency loss term")
    command.add_argument('--clean-features', '--feature-level', dest='feature_level', action='store_true', help='fit cleaner feature targets through the fixed vocoder, cache them, then train the acoustic model; validation holds out whole recordings; requires --run')
    command.add_argument('--capture-cache', help='saved feature folder (default --run/captures); compatible captures are reused automatically')
    command.add_argument('--capture-iterations', type=int, default=150, help='fitting iterations per phrase before acoustic training (default 150)')
    command.add_argument('--capture-lr', type=float, default=.01, help='feature fitting learning rate (default .01)')
    command.add_argument('--capture-only', action='store_true', help='prepare and save clean features, then stop before training; rerun without this flag to train')
    command.add_argument('--feature-audio-weight', type=float, help='clean features: sound objective weight (default 1, or 0 with spectral detail)')
    command.add_argument('--spectral-detail', action='store_true', help='experimental training-only spectral-feature critic; saves a separate last-step Detail voice and includes it in the Flat comparison')
    command.add_argument('--two-pass', action='store_true', help='train a new voice (acoustic with optional duration/pitch), then automatically capture features and refine acoustic spectral detail; requires a new --run folder')
    command.add_argument('--detail-steps', type=int, default=400, help='two-pass: acoustic updates in the second pass (default 400); --steps controls the first pass')
    command.add_argument('--detail-lr', type=float, default=2e-5, help='two-pass: second-pass learning rate (default 2e-5)')
    command.add_argument('--detail-lr-end', type=float, default=4e-6, help='two-pass: second-pass final learning rate (default 4e-6)')
    command.add_argument('--detail-anchor', type=float, default=.2, help='two-pass: second-pass pull toward the initial voice (default .2)')
    command.add_argument('--detail-batch', type=int, default=2, help='two-pass: second-pass phrases per update (default 2)')
    command.add_argument('--feature-adversarial-weight', type=float, default=.01, help='spectral-detail adversarial feedback weight (default .01)')
    command.add_argument('--feature-matching-weight', type=float, default=.05, help='spectral-detail learned feature matching weight (default .05)')
    command.add_argument('--feature-critic-warmup', type=int, default=300, help='spectral-detail preparation updates before acoustic training (default 300)')
    command.add_argument('--feature-guide-weight', type=float, default=.1, help='clean features: auxiliary feature-distance weight alongside sound supervision (default .1)')
    command.add_argument('--audio-objective', choices=('reconstruction','legacy'), default='reconstruction', help='sound objective: phase-independent reconstruction (default), or legacy objective for old-run reproduction')
    add_flat_arguments(command, training=True)
    command.set_defaults(handler=finetune)

    command = commands.add_parser("import-lab", help="convert HTS/vLabeler .lab alignments and their wavs into a dataset")
    command.add_argument("--corpus", help="TrainV6 corpus: a directory of <name>.wav and <name>.lab (or wav/ and lab/), or a manifest.json")
    command.add_argument("--labs", help="directory of <name>.lab files (start end phoneme, 100 ns units)")
    command.add_argument("--wavs", help="directory of the matching <name>.wav files")
    command.add_argument("--songs", help="comma-separated names to import; default every .lab with a matching .wav")
    command.add_argument("--output", required=True)
    command.add_argument("--map", nargs="*", default=[], help="phoneme replacements such as vf=cl")
    command.add_argument("--voice", help="also write ph_num word spans, using this voice's phone categories")
    command.add_argument("--language", default="japanese", type=language_name, help="phone set for --voice")
    command.set_defaults(handler=import_lab)

    command = commands.add_parser("convert-dict", help="re-spell a DiffSinger dataset with SV's dictionary for its language")
    command.add_argument("--data", required=True, help="source dataset (read only)")
    command.add_argument("--output", required=True, help="new dataset directory; its wavs/ links to the source")
    command.add_argument("--source-dict", required=True, help="the dataset's syllable dictionary, e.g. DiffSinger's opencpop-extension.txt")
    command.add_argument("--target-dict", required=True, help="SV's dictionary, e.g. clf-data/mandarin-xsampa-dict.txt")
    command.add_argument("--voice", required=True, help="voice whose phone categories mark the target nuclei")
    command.add_argument("--language", required=True, type=language_name)
    command.add_argument("--coda-share", type=float, default=0.3, help="fraction of a rhyme given to its coda (SV's duration models average about 0.3)")
    command.set_defaults(handler=convert_dict)

    command = commands.add_parser("evaluate", help="held-out metrics of one or more voices on a dataset, with renders to listen to")
    command.add_argument("--voice", required=True, action="append", help="repeat to compare several voices, e.g. the base and its finetune")
    command.add_argument("--data", required=True)
    command.add_argument("--language", required=True, type=language_name)
    command.add_argument("--models", default="acoustic")
    command.add_argument("--validation", type=float, default=0.1)
    command.add_argument("--phoneme-map")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--device", default=DEFAULT_DEVICE, help=f"default {DEFAULT_DEVICE}")
    command.add_argument("--out", help="write metrics.json and, per held-out phrase, the recording next to each voice's render (recorded timing and pitch)")
    command.add_argument("--max-phrases", type=int, default=4, help="held-out phrases rendered to --out")
    command.add_argument('--split-run', help='use the exact validation phrases from a clean-feature run folder')
    add_flat_arguments(command)
    command.add_argument("--praat", action="store_true", help="Use Praat? Extract F0 with Praat instead of RMVPE pitch (RMVPE's pitch keeps Praat's voiced/unvoiced decisions either way)")
    command.set_defaults(handler=evaluate)

    command = commands.add_parser("pitch-search", help="give a voice the installed F0 model and pitch embedding that best match a dataset's singing")
    command.add_argument("--voice", required=True, help="voice to receive the pitch model")
    command.add_argument("--data", required=True, help="dataset with notes (ph_num, note_seq)")
    command.add_argument("--output", required=True, help="voice.nofs path, or databases/<name>/ directory for info voices")
    command.add_argument("--language", required=True, type=language_name)
    command.add_argument("--library", help="install directory with databases/ and models/ to search; default the voice's own")
    command.add_argument("--screen-phrases", type=int, default=8, help="phrases every model/embedding pair is scored on")
    command.add_argument("--keep", type=int, default=32, help="best pairs re-scored on --phrases")
    command.add_argument("--phrases", type=int, default=64)
    command.add_argument("--show", type=int, default=10, help="ranked pairs printed")
    command.add_argument("--report", help="write the re-scored ranking to this JSON file")
    command.add_argument("--phoneme-map")
    command.add_argument("--name")
    command.add_argument("--version")
    command.add_argument("--device", default=DEFAULT_DEVICE, help=f"default {DEFAULT_DEVICE}")
    command.add_argument("--praat", action="store_true", help="Use Praat? Extract F0 with Praat instead of RMVPE pitch (RMVPE's pitch keeps Praat's voiced/unvoiced decisions either way)")
    command.set_defaults(handler=pitch_search)

    command = commands.add_parser("synthesize-dataset", help="render a labelled DiffSinger-style dataset with a voice")
    command.add_argument("--voice", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--phrases", type=int, default=40)
    command.add_argument("--language", default="japanese", type=language_name)
    command.add_argument("--notes", type=int, default=8)
    command.add_argument("--seed", type=int, default=0)
    command.set_defaults(handler=synthesize_dataset)

    command = commands.add_parser("package", help="build an installable .sfpk from an info voice, keeping only the vocal modes you trained")
    command.add_argument("--voice", required=True, help="databases/<name>/info.<version>.nofs; its models are read from the sibling models/ tree")
    command.add_argument("--output", required=True, help=".sfpk file to write")
    command.add_argument("--vocal-modes", required=True, help="comma-separated vocal modes to keep (\"\" for none); the base voice's other modes are stripped")
    command.add_argument("--profile", help="profile image (default profile.png next to the voice)")
    command.add_argument("--background", help="background image (default background.png next to the voice)")
    command.add_argument("--translation", nargs="*", default=[], help="display names per UI language, e.g. 简体中文=乐正绫 日本語=楽正綾")
    command.add_argument("--name", help="install under this singer name instead of the voice's own (keeps it apart from an installed voice of the same name)")
    command.add_argument("--vendor", help="vendor shown for the voice (default the voice's own; a renamed voice gets none)")
    command.set_defaults(handler=package)

    command = commands.add_parser("inspect", help="summarise a voice's models and phone sets")
    command.add_argument("--voice", required=True)
    command.set_defaults(handler=inspect)

    command = commands.add_parser("add-language", help="initialize distinct phonemes and a language embedding from an explicit JSON specification")
    command.add_argument("--voice", required=True)
    command.add_argument("--spec", required=True, help="custom language specification JSON")
    command.add_argument("--output", required=True, help="separate voice.nofs path or databases/<name>/ directory")
    command.add_argument("--name")
    command.add_argument("--version", default="300")
    command.set_defaults(handler=add_language)

    command = commands.add_parser("webui", help="run every command from a browser page")
    command.add_argument("--host", default="127.0.0.1", help="address to listen on; anything but localhost lets others on the network run commands")
    command.add_argument("--port", type=int, default=7860)
    command.add_argument("--no-browser", action="store_true", help="do not open the page")
    command.set_defaults(handler=webui)
    for command in commands.choices.values():
        command.add_argument("--config", action="append", default=[], metavar="FILE", help="JSON file of option values; repeat for several, later files win and command-line options override them")
    return parser


def f0_method(arguments) -> str:
    return "praat" if arguments.praat else "rmvpe"


def language_name(value: str) -> str:
    return LANGUAGE_CODES.get(value, value)


def apply_configs(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    reader = argparse.ArgumentParser(add_help=False)
    reader.add_argument("--config", action="append", default=[])
    paths = reader.parse_known_args(argv)[0].config
    if not paths:
        return
    commands = parser._subparsers._group_actions[0].choices
    name = next(argument for argument in argv if argument in commands)
    command = commands[name]
    values = {}
    for path in paths:
        loaded = json.loads(Path(path).read_text("utf-8"))
        if not isinstance(loaded, dict):
            raise SystemExit(f"{path}: a config is a JSON object of option values")
        values.update({key.replace("-", "_"): value for key, value in loaded.items()})
    known = {}
    for action in command._actions:
        if action.option_strings and action.dest not in ("help", "config"):
            known[action.dest] = action
            known.update({option.lstrip("-").replace("-", "_"): action for option in action.option_strings})
    if unknown := sorted(set(values) - known.keys()):
        raise SystemExit(f"{name} has no such options: {', '.join(unknown)}")
    for key, value in values.items():
        known[key].required = False
        command.set_defaults(**{known[key].dest: value})


def main(argv=None) -> None:
    confirm_not_paid()
    argv = list(sys.argv[1:] if argv is None else argv)
    root = parser()
    apply_configs(root, argv)
    arguments = root.parse_args(argv)
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
