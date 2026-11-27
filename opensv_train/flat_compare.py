"""Public direct-Flat comparison; no research files or fixed voice identities."""
from __future__ import annotations

import dataclasses
import hashlib
from importlib.resources import files
import json
import math
import os
from pathlib import Path
import re
import threading
import time

import numpy as np
import soundfile as sf
import torch

from .capture_loss import CaptureObjective
from .clean_workflow import atomic_json, phrase_identity
from .flat_runtime import OwnedFlat, check_build, flat_executable, flat_library, sha256
from .harmonicity import contrast_error, harmonic_contrast
from .metrics import _mel_power
from .modulation_loss import EnvelopeModulationLoss
from .voice import Voice

SUPPORTED_TIMESTAMP = 0x66e2ba12
BOUNDARY = ('Actual Flat context preparation, acoustic networks, latent controls, feature decoder and vocoder. '
            'Recorded phone timing and pitch, deterministic latent noise, and exported speaker/style vectors are supplied externally. '
            'Automatic GUI pitch/duration and GUI expression controls are not exercised.')


def check_setup(flat=None, library=None, voices=(), output=None):
    if os.name != 'nt':
        raise ValueError('Direct Flat comparison currently requires Windows')
    try:
        import frida
    except ImportError as error:
        raise ValueError('Install direct Flat support with: pip install -e ".[flat]"') from error
    if any(voice.files.info is None for voice in voices):
        raise ValueError('Direct Flat comparison currently supports info.<version>.nofs voices')
    executable = flat_executable(flat); check_build(executable)
    library = flat_library(library, voices)
    if output:
        directory = Path(output).expanduser()
        if directory.is_dir() and any(directory.iterdir()) and not (directory/'flat_comparison.json').exists():
            raise ValueError('Choose an empty comparison folder for direct Flat results')
    return executable, library


def rms(value):
    return float(np.sqrt(np.mean(np.asarray(value, np.float64) ** 2)))


def mode_for(acoustic, requested):
    return requested if requested in acoustic.vocal_modes else None


def conditioning(acoustic, phrase, seed):
    device = acoustic.controls.device
    phones = phrase.timed_phonemes(); hz, _ = phrase.frame_f0()
    pitch = torch.from_numpy(np.log(hz).astype(np.float32)).to(device)
    counts = np.array([phone.frames for phone in phones])
    unified, languages = acoustic.phoneme_indices(phones)
    raw = np.zeros((len(phones), len(acoustic.unified.symbols) + 1), np.float32)
    raw[np.arange(len(phones)), unified] = 1
    raw[:, -1] = np.log((counts * np.float32(.005)).astype(np.float32) + np.float32(.05))
    selected_mode = mode_for(acoustic, phrase.utterance.style)
    weights = None
    if selected_mode is not None:
        weights = torch.zeros(len(acoustic.vocal_modes), device=device)
        weights[acoustic.vocal_modes.index(selected_mode)] = 1
    with torch.no_grad():
        expected = acoustic(phones, pitch, seed=seed, mode_weights=weights)
        normalized = acoustic.phoneme_normalizer.normalize(torch.from_numpy(raw).to(device))
        normalized_pitch = acoustic.pitch_normalizer.normalize(pitch[:, None]).squeeze(1)
        styles = acoustic.default_style_vector().expand(len(hz), -1)
        if weights is not None:
            deltas = torch.stack([value - acoustic.default_style_vector() for value in acoustic.mode_style_vectors()])
            styles = styles + weights @ deltas
        payload = dict(phones=normalized.cpu().tolist(), counts=counts.tolist(), f0=hz.astype(np.float32).tolist(),
            pitch=normalized_pitch.cpu().tolist(), noise=acoustic.latent_noise(len(hz), seed).cpu().tolist(),
            speakers=acoustic.speaker_vector().expand(len(hz), -1).cpu().tolist(), styles=styles.cpu().tolist(), languages=languages.tolist())
    return payload, expected, selected_mode


class NativeFlat:
    def __init__(self, pid, timeout=60):
        try:
            import frida
        except ImportError as error:
            raise ValueError('Flat comparison support is missing. Install TrainSV with its flat extra: pip install -e ".[flat]"') from error
        self.frida, self.timeout = frida, timeout
        self.session = frida.attach(pid)
        try:
            self.script = self.session.create_script(files('opensv_train').joinpath('flat_native.js').read_text(encoding='utf-8'))
            self.script.load()
            self.identity = self.call('info')
            if self.identity['timestamp'] != SUPPORTED_TIMESTAMP or self.identity['machine'] != 0x8664:
                raise ValueError('This Flat build is not supported for direct comparison; expected the verified Windows x64 build 66e2ba12')
        except BaseException:
            self.session.detach()
            raise

    def call(self, name, *args):
        cancellable = self.frida.Cancellable()
        timer = threading.Timer(self.timeout, cancellable.cancel); timer.daemon = True; timer.start()
        try:
            with cancellable:
                return getattr(self.script.exports_sync, name)(*args)
        except self.frida.OperationCancelledError as error:
            raise TimeoutError(f'Flat took too long during {name}; the comparison instance will be closed') from error
        finally:
            timer.cancel()

    def close(self):
        cancellable = self.frida.Cancellable()
        timer = threading.Timer(5, cancellable.cancel); timer.daemon = True; timer.start()
        try:
            with cancellable:
                self.session.detach()
        except (self.frida.InvalidOperationError, self.frida.OperationCancelledError):
            pass
        finally:
            timer.cancel()

    def identify(self, voices, phrase, seed, deadline, log):
        counts = []; remaining = 96
        for count in phrase.phone_frames:
            if remaining <= 0: break
            counts.append(min(count, remaining)); remaining -= counts[-1]
        probe = dataclasses.replace(phrase, phones=phrase.phones[:len(counts)], phone_frames=counts,
                                    end=phrase.start + sum(counts) * .005)
        expected = [conditioning(voice.acoustic, probe, seed)[:2] for voice in voices]
        last_error = 'voice models have not loaded'
        needed = {role: len({hashlib.sha256(voice.files.models[role].serialize()).hexdigest() for voice in voices})
                  for role in ('acoustic','vocoder')}
        previous = None
        while time.monotonic() < deadline:
            inventory = self.call('inspect')
            bodies = [item['address'] for item in inventory if item['kind'] == 'acoustic']
            vocoders = [item['address'] for item in inventory if item['kind'] == 'vocoder']
            fingerprint = sorted((item['kind'],item['address']) for item in inventory)
            if len(bodies)<needed['acoustic'] or len(vocoders)<needed['vocoder'] or fingerprint!=previous:
                previous=fingerprint
                time.sleep(2); continue
            matches = []
            try:
                for voice, (payload, output) in zip(voices, expected):
                    candidates = []
                    for address in bodies:
                        try:
                            result = self.call('infer', address, payload)
                            actual = np.asarray(result['normalized'], np.float32)
                            same_input, _ = reference_with_native_context(voice.acoustic, probe, seed, result['context_input'])
                        except self.frida.core.RPCException:
                            continue  # A loader-owned temporary may have been released since the scan.
                        except ValueError:
                            continue  # This model's encoder/context belongs to another voice.
                        reference = same_input.normalized.detach().cpu().numpy()
                        if actual.shape == reference.shape:
                            candidates.append((rms(actual-reference), float(abs(actual-reference).max()), address))
                    if not candidates:
                        raise ValueError('No matching acoustic model loaded')
                    error, maximum, acoustic = min(candidates)
                    if error > 1e-4 or maximum > .002:
                        raise ValueError('Loaded Flat acoustic models do not match the requested voice')
                    frames = output.frames.detach().cpu().numpy().copy()
                    frames[:, 1] = np.asarray(payload['f0'], np.float32)
                    with torch.no_grad():
                        reference = voice.vocoder(torch.from_numpy(frames).to(voice.acoustic.controls.device), deterministic_noise=True).samples.cpu().numpy()
                    candidates = []
                    for address in vocoders:
                        try:
                            actual = np.asarray(self.call('render', address, frames.tolist()), np.float32)
                        except self.frida.core.RPCException:
                            continue
                        if actual.shape == reference.shape:
                            candidates.append((rms(actual-reference), float(abs(actual-reference).max()), address))
                    if not candidates:
                        raise ValueError('No matching vocoder loaded')
                    audio_error, audio_max, vocoder = min(candidates)
                    if audio_error > max(1e-7, rms(reference)*1e-4) or audio_max > max(2e-5, float(abs(reference).max())*2e-4):
                        raise ValueError('Loaded Flat vocoders do not match the requested voice')
                    matches.append(dict(acoustic=acoustic, vocoder=vocoder, normalized_rms_error=error,
                                        normalized_max_error=maximum, vocoder_rms_error=audio_error))
                return matches
            except ValueError as error:
                last_error = str(error)
                log('Flat is loading the comparison voices...')
                time.sleep(2)
        raise TimeoutError(f'Flat voices did not become ready: {last_error}. Check --flat-library points to the library used by Flat.')


def reference_with_native_context(acoustic, phrase, seed, context_input):
    """Check context construction, then compare networks at identical inputs.

    CPU/AVX and CUDA cosine rounding can differ by a few float32 ULPs. One
    such difference at an int16 rounding boundary can propagate through the
    quantized networks. Keep this input check separate from network parity.
    """
    device = acoustic.controls.device
    hz, _ = phrase.frame_f0()
    pitch = torch.from_numpy(np.log(hz).astype(np.float32)).to(device)
    selected_mode = mode_for(acoustic, phrase.utterance.style)
    weights = None
    if selected_mode is not None:
        weights = torch.zeros(len(acoustic.vocal_modes), device=device)
        weights[acoustic.vocal_modes.index(selected_mode)] = 1
    with torch.no_grad():
        independent = acoustic.frame_features(phrase.timed_phonemes(), pitch, weights)
        native = np.asarray(context_input, np.float32)
        expected = independent.cpu().numpy()
        if native.shape != expected.shape or not np.isfinite(native).all():
            raise ValueError('Flat returned invalid acoustic context features')
        delta = native-expected
        maximum, error = float(abs(delta).max()), rms(delta)
        if maximum > 1e-6 or error > 1e-7:
            raise ValueError(f'Flat acoustic context differs from the requested inputs (max {maximum:.6g}, RMS {error:.6g})')
        reference = acoustic.forward_features(torch.from_numpy(native).to(device), pitch, seed=seed)
    return reference, dict(context_max_error=maximum, context_rms_error=error,
                          network_reference='identical Flat-prepared context features')


def measurements(wave, target, hz, voiced):
    prediction = torch.from_numpy(wave); reference = torch.from_numpy(target)
    f0 = torch.from_numpy(hz.astype(np.float32)); mask = torch.from_numpy(voiced)
    with torch.no_grad():
        objective = CaptureObjective(reference, f0, mask)
        terms = {key: float(value) for key, value in objective(prediction).items()}
        terms['modulation_error'] = float(EnvelopeModulationLoss(reference, f0, mask)(prediction))
        matched = prediction * (rms(target) / max(rms(wave), 1e-12))
        target_mel = _mel_power(reference); predicted_mel = _mel_power(matched)
        floor = target_mel.max().clamp_min(1e-12) * 1e-6
        active = target_mel.sum(0) > target_mel.sum(0).max() * .001
        mel = (10*torch.log10(predicted_mel+floor)-10*torch.log10(target_mel+floor)).abs()
        terms.update(rms_matched_mel_db=float(mel[:, active].mean()) if active.any() else 0.,
            harmonic_noise_error_db=terms['harmonic_noise']*10,
            independent_harmonic_contrast_error_db=float(contrast_error(harmonic_contrast(prediction, f0, mask, 240),
                                                                       harmonic_contrast(reference, f0, mask, 240))))
    if not all(math.isfinite(value) for value in terms.values()):
        raise ValueError('Nonfinite Flat comparison measurement')
    return terms


def equal_loudness(waves):
    target = rms(waves[0])
    gains = [target/max(rms(wave), 1e-12) for wave in waves]
    peak = max(float(abs(wave*gain).max()) for wave, gain in zip(waves, gains))
    common = .85/max(peak, 1e-9)
    return [wave*gain*common for wave, gain in zip(waves, gains)], dict(per_clip=gains, common=common)


def voice_identity(voice):
    paths = [voice.files.path, *voice.files.info.models.values()]
    return dict(path=str(voice.files.path.resolve()), name=voice.files.metadata.get('.name', voice.files.path.stem),
                files={str(path.resolve()): sha256(path) for path in paths})


def cache_valid(output, case):
    paths = case.get('artifacts', {})
    if not paths:
        return False
    root = Path(output).resolve()
    for relative, expected in paths.items():
        path = (root/relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != expected:
            return False
    return True


def compare(voice_paths, phrases, output, *, flat=None, library=None, device='cpu', seed=5489, timeout=120, split_run=None, log=print):
    if os.name != 'nt':
        raise ValueError('Direct Flat comparison currently requires Windows')
    try:
        import frida  # Fail before staging banks when the optional dependency is missing.
    except ImportError as error:
        raise ValueError('Install direct Flat support with: pip install -e ".[flat]"') from error
    if not phrases:
        raise ValueError('No held-out phrases to compare; choose a nonzero validation split')
    if any(not 1 <= phrase.frames <= 4096 for phrase in phrases):
        raise ValueError('Direct Flat comparison needs phrases of at most 20.48 seconds; split longer phrases at silences first')
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    voices = [Voice.load(path).to(device).eval().requires_grad_(False) for path in voice_paths]
    if any(voice.files.info is None for voice in voices):
        raise ValueError('Direct Flat comparison currently supports info.<version>.nofs voices')
    executable, library = check_setup(flat, library, voices, output)
    identities = [voice_identity(voice) for voice in voices]
    implementation = {name: hashlib.sha256(files('opensv_train').joinpath(name).read_bytes()).hexdigest() for name in
        ('flat_native.js', 'flat_compare.py', 'flat_runtime.py', 'windows_process.py', 'acoustic.py', 'vocoder.py', 'common.py', 'layers.py',
         'native_activations.py', '_fixedpoint_cuda.py', 'capture_loss.py', 'harmonic_loss.py', 'modulation_loss.py', 'losses.py', 'metrics.py', 'harmonicity.py', 'data.py')}
    specification = dict(format=1, voices=identities, phrases=[phrase_identity(phrase) for phrase in phrases], seed=seed,
        launcher=str(executable), launcher_sha256=sha256(executable), engine_sha256=sha256(executable.parent/'synthv-studio.mz'),
        sidecars={path.name:sha256(path) for path in (executable.parent/'synthv-flat.dll',executable.parent/'synthv-studio.dll') if path.is_file()},
        library=str(library), boundary=BOUNDARY, implementation=implementation, reference_device=str(device))
    output = Path(output).expanduser().resolve(); manifest = output/'flat_comparison.json'
    if manifest.exists():
        report = json.loads(manifest.read_text(encoding='utf-8'))
        if report['specification'] != specification:
            raise ValueError('These Flat results belong to different voices, inputs or settings. Choose a new --out folder.')
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError('Choose an empty --out folder for a new direct Flat comparison')
        output.mkdir(parents=True, exist_ok=True)
        report = dict(backend='flat', state='preparing', specification=specification, cases=[],
            held_out='These phrases were held out from the continuation. Validation phrases select checkpoints and are not an independent final test. The starting voice may have seen the recordings.',
            split_run=str(Path(split_run).resolve()) if split_run else None)
        atomic_json(manifest, report)
    existing = {case['index']: case for case in report['cases'] if cache_valid(output, case)}
    pending = [i for i in range(len(phrases)) if i not in existing]
    log(f'flat comparison 0/{len(phrases)}: {len(existing)} saved phrases available')
    if pending:
        native = None
        try:
            report['state'] = 'starting'; atomic_json(manifest, report)
            log('Starting a separate Flat comparison instance...')
            with OwnedFlat(executable, library, voices, output/'_flat_session', timeout, log) as instance:
                native = NativeFlat(instance.engine)
                try:
                    matches = native.identify(voices, phrases[pending[0]], seed, time.monotonic()+timeout, log)
                    report.update(engine=native.identity, native_models=matches, state='rendering')
                    atomic_json(manifest, report)
                    for number in pending:
                        phrase = phrases[number]; hz, voiced = phrase.frame_f0(); original = phrase.audio().astype(np.float32)
                        case_id = f'{number+1:03d}_' + re.sub(r'[^a-zA-Z0-9_-]', '_', phrase.utterance.name)[:60] + f'_{round(phrase.start*1000)}'
                        directory = output/case_id; (directory/'raw').mkdir(parents=True, exist_ok=True)
                        waves = [original]; scores = {}; parity = {}; modes = {}
                        for index, (voice, match) in enumerate(zip(voices, matches)):
                            payload, expected, mode = conditioning(voice.acoustic, phrase, seed)
                            result = native.call('infer', match['acoustic'], payload)
                            frames = np.asarray(result['frames'], np.float32); normalized = np.asarray(result['normalized'], np.float32)
                            if frames.shape != (phrase.frames, 72) or not np.isfinite(frames).all():
                                raise ValueError('Flat returned invalid acoustic frames')
                            independent_delta = normalized-expected.normalized.detach().cpu().numpy()
                            expected, context_check = reference_with_native_context(voice.acoustic, phrase, seed, result['context_input'])
                            delta = normalized-expected.normalized.detach().cpu().numpy()
                            if not np.isfinite(normalized).all() or rms(delta)>1e-4 or float(abs(delta).max())>.002:
                                raise ValueError(f'The loaded Flat acoustic model failed its prediction match check: {phrase.utterance.name}, voice {index}, max {float(abs(delta).max()):.6g}, RMS {rms(delta):.6g}')
                            wave = np.asarray(native.call('render', match['vocoder'], frames.tolist()), np.float32)
                            if wave.shape != original.shape or not np.isfinite(wave).all():
                                raise ValueError('Flat returned invalid audio')
                            with torch.no_grad():
                                reference = voice.vocoder(torch.from_numpy(frames).to(device), deterministic_noise=True).samples.cpu().numpy()
                            error = rms(reference-wave); signal = rms(wave)
                            if error > max(1e-7, signal*.001):
                                raise ValueError('The loaded Flat vocoder failed its rendered-audio match check')
                            label = f'{index}_{identities[index]["name"]}'
                            modes[label] = mode or '(default)'
                            if phrase.utterance.style and mode is None:
                                log(f'{identities[index]["name"]}: dataset mode {phrase.utterance.style!r} is unavailable; using its default style')
                            scores[label] = measurements(wave, original, hz, voiced)
                            scores[label]['voicing_error'] = float(np.mean((frames[:, 0] >= .5) != voiced))
                            parity[label] = dict(normalized_max_error=float(abs(delta).max()), normalized_rms_error=rms(delta),
                                normalized_exact=bool(np.count_nonzero(delta)==0), audio_max_error=float(abs(reference-wave).max()),
                                audio_error_db_below_signal=float(20*np.log10(max(signal, 1e-12)/max(error, 1e-15))),
                                independent_normalized_max_error=float(abs(independent_delta).max()),
                                independent_normalized_rms_error=rms(independent_delta), **context_check)
                            np.savez_compressed(directory/'raw'/f'{index}_frames.npz', frames=frames, normalized=normalized)
                            waves.append(wave)
                        equal, gains = equal_loudness(waves)
                        names = ['recording', *[f'{i}_'+re.sub(r'[^a-zA-Z0-9_-]', '_', item['name']) for i, item in enumerate(identities)]]
                        players = []
                        for i, (name, raw, matched) in enumerate(zip(names, waves, equal)):
                            sf.write(directory/'raw'/f'{name}.wav', raw, 48000, subtype='FLOAT')
                            sf.write(directory/f'{name}.wav', matched, 48000, subtype='FLOAT')
                            players.append(dict(label='recording' if i==0 else f'{i-1}_{identities[i-1]["name"]}', path=f'{case_id}/{name}.wav'))
                        montage = []
                        for wave in equal: montage.extend([wave, np.zeros(24000, np.float32)])
                        sf.write(directory/'comparison.wav', np.concatenate(montage[:-1]), 48000, subtype='FLOAT')
                        players.append(dict(label='Original → voices in order', path=f'{case_id}/comparison.wav'))
                        artifacts = {str(path.relative_to(output)): sha256(path) for path in directory.rglob('*') if path.is_file()}
                        case = dict(index=number, id=case_id, name=f'{phrase.utterance.name} ({phrase.start:.2f}s)',
                            key=specification['phrases'][number]['key'], files=players, gains=gains, metrics=scores, parity=parity, modes=modes, artifacts=artifacts)
                        existing[number] = case; report['cases'] = [existing[key] for key in sorted(existing)]
                        atomic_json(manifest, report)
                        log(f'flat comparison {len(existing)}/{len(phrases)}: saved {phrase.utterance.name}')
                finally:
                    native.close(); native = None
        except BaseException as error:
            report.update(state='failed', error=str(error)); atomic_json(manifest, report)
            raise
    labels = list(existing[0]['metrics'])
    report['cases'] = [existing[index] for index in range(len(phrases))]
    report['mean_metrics'] = {label: {key: float(np.mean([case['metrics'][label][key] for case in report['cases']]))
        for key in report['cases'][0]['metrics'][label]} for label in labels}
    report['state'] = 'complete'; report.pop('error', None)
    for voice in identities:
        if any(sha256(path) != expected for path, expected in voice['files'].items()):
            raise ValueError('A source voice changed while Flat was comparing it')
    atomic_json(output/'metrics.json', {label: {'voice': identities[index]['path'], **report['mean_metrics'][label]}
                                       for index, label in enumerate(labels)})
    atomic_json(manifest, report)
    summary = ['# Direct Flat comparison', '', BOUNDARY, '', report['held_out'], '',
               f'Compared {len(phrases)} held-out phrases. Each listening set is original recording, then voices in the supplied order. ',
               'Listening files are independently RMS-matched and share a peak-safe gain. Unmodified recordings, raw Flat audio, input frames and gain values are retained in each phrase folder.', '',
               'Temporary test-bank aliases are removed after comparison. Verified content-matched models remain cached in the Flat library. Existing voice files are preserved.', '',
               'These measurements do not establish that buzzing is gone; judge the saved listening clips.']
    (output/'README.md').write_text('\n'.join(summary)+'\n', encoding='utf-8')
    log(f'Flat comparison complete: {output}')
    return report
