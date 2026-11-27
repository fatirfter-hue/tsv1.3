from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from opensv_train.acoustic import TimedPhoneme
from opensv_train.common import find_language
from opensv_train.duration import Syllable
from opensv_train.languages import expand_language, load_specification, parameter_hash
from opensv_train.pitch import PitchNote
from opensv_train.synthetic import random_phrase
from opensv_train.voice import Voice, load_voice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True, help='stock voice the language was added to')
    parser.add_argument('--voice', type=Path, required=True, help='initialized voice')
    parser.add_argument('--output', type=Path, required=True, help='verification report path')
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[2]
    base, saved = args.base, args.voice
    stock, expanded = Voice.load(base), Voice.load(saved)
    spec = load_specification(root / 'languages/french/millefeuille.json')
    files = load_voice(base)
    original_bytes = {role: model.serialize() for role, model in files.models.items()}
    fresh_files, manifest = expand_language(files, spec)
    fresh = Voice(fresh_files)
    assert original_bytes == {role: model.serialize() for role, model in files.models.items()}
    assert all(parameter_hash(fresh.models[role]) == parameter_hash(expanded.models[role]) for role in stock.models)

    output = {}
    shared = {symbol for symbol, entry in spec['phonemes'].items() if entry.get('share')}
    for role in ('duration', 'pitch', 'acoustic'):
        table = getattr(expanded, role).phone_sets[find_language(getattr(expanded, role).phone_sets, 'french')]
        assert list(table.symbols) == list(spec['phonemes']), f'{role} french table symbols differ from the spec'
        assert table.name == 'french-millefeuille-phones'
        targets = list(table.unified)
        for symbol, target in zip(table.symbols, targets):
            if symbol in shared:
                mandarin = getattr(expanded, role).phone_sets[find_language(getattr(expanded, role).phone_sets, 'mandarin')]
                expected = mandarin.unified[mandarin.symbols.index(symbol)]
                assert target == expected, f'{role} {symbol} must stay on the shared {expected} identity'
            else:
                assert target == f'FR_{symbol}', f'{role} {symbol} routes to {target}, not FR_{symbol}'
        french_targets = [target for symbol, target in zip(table.symbols, targets) if symbol not in shared]
        assert len(set(french_targets)) == len(french_targets), f'{role} french phones share unified identities'
        output[f'{role}_table'] = {'symbols': len(table.symbols), 'distinct_unified': len(set(french_targets))}

    stock_targets = {}
    for role in ('duration', 'pitch', 'acoustic'):
        for table in getattr(stock, role).phone_sets:
            stock_targets.setdefault(role, set()).update(table.unified)

    unchanged = {}
    rng = np.random.default_rng(21)
    with torch.no_grad():
        for table in stock.acoustic.phone_sets:
            language = table.name
            symbols = [symbol for symbol in table.symbols if symbol not in ('sil', 'pau', 'br', 'cl')]
            phones = [TimedPhoneme(language, symbol, 3) for symbol in symbols]
            log_f0 = torch.full((len(phones) * 3,), float(np.log(220)))
            before = stock.acoustic.frame_features(phones, log_f0)
            after = expanded.acoustic.frame_features(phones, log_f0)
            torch.testing.assert_close(after, before, atol=2e-6, rtol=2e-6)
            audio_before = stock.acoustic(phones, log_f0).normalized
            audio_after = expanded.acoustic(phones, log_f0).normalized
            torch.testing.assert_close(audio_after, audio_before, atol=2e-5, rtol=2e-5)
            syllables = random_phrase(stock.duration.phone_sets, language, rng, notes=4)
            durations_before = stock.duration.predict(syllables)
            durations_after = expanded.duration.predict(syllables)
            np.testing.assert_allclose([p.seconds for p in durations_after], [p.seconds for p in durations_before], atol=1e-6, rtol=1e-5)
            notes = [PitchNote(s, silence=s.phonemes == ['sil']) for s in syllables]
            before_pitch = stock.pitch.predict(notes, durations_before)
            after_pitch = expanded.pitch.predict(notes, durations_after)
            np.testing.assert_allclose(after_pitch, before_pitch, atol=1e-5, rtol=1e-5)
            unchanged[language] = {'max_feature_error': float((after - before).abs().max()),
                                   'max_acoustic_error': float((audio_after - audio_before).abs().max()),
                                   'max_pitch_error': float(np.max(np.abs(after_pitch - before_pitch)))}
        phones = [TimedPhoneme('french', symbol, 3) for symbol in spec['phonemes']]
        log_f0 = torch.full((len(phones) * 3,), float(np.log(220)))
        actual = expanded.acoustic(phones, log_f0).frames
        assert torch.isfinite(actual).all()
        output['stock_languages'] = unchanged
        output['french_frames'] = list(actual.shape)
        sys.path.insert(0, str(root / 'tests'))
        import parity
        if parity.HARNESS.exists():
            engine = parity.run({'voice': str(saved), 'command': 'acoustic',
                                 'phonemes': [{'language': p.language, 'symbol': p.symbol, 'frames': p.frames} for p in phones],
                                 'seed': 5489}, {'logF0': log_f0.numpy()})['frames']
            np.testing.assert_allclose(actual.numpy(), engine, atol=2e-3, rtol=1e-3)
            output['opensv_french_runtime_max_error'] = float(np.max(np.abs(actual.numpy() - engine)))

    french_phones = [TimedPhoneme('french', symbol, 3) for symbol in spec['phonemes']]
    expanded.acoustic.frame_features(french_phones, log_f0).square().mean().backward()
    assert expanded.acoustic.language_embedding.weight.grad[:, -1].abs().sum() > 0
    for tap in expanded.acoustic.phoneme_encoder.layers[0].taps:
        assert tap.weight.grad[:, 111:-1].abs().sum() > 0
    syllables = [Syllable('french', ['sil'], .1, 60), Syllable('french', ['b', 'on'], .4, 60),
                 Syllable('french', ['j', 'ou', 'r'], .4, 62), Syllable('french', ['sil'], .1, 62)]
    expanded.duration.zero_grad()
    expanded.duration(expanded.duration.prepare(syllables)).square().mean().backward()
    assert expanded.duration.language_embedding.weight.grad[:, -1].abs().sum() > 0
    assert expanded.duration.phoneme_embedding.weight.grad[:, 111:].abs().sum() > 0
    durations = expanded.duration.predict(syllables)
    notes = [PitchNote(s, silence=s.phonemes == ['sil']) for s in syllables]
    expanded.pitch.zero_grad()
    expanded.pitch(expanded.pitch.prepare(notes, durations)).square().mean().backward()
    assert expanded.pitch.language_embedding.weight.grad[:, -1].abs().sum() > 0
    output['new_parameters_receive_gradients'] = True
    for broken in ('duplicate', 'bad_category', 'bad_source', 'bad_normalizer'):
        invalid = copy.deepcopy(spec)
        invalid_files = copy.deepcopy(files)
        if broken == 'duplicate':
            invalid['name'] = 'japanese'
        elif broken == 'bad_category':
            invalid['phonemes']['ah']['category'] = 'not-a-category'
        elif broken == 'bad_source':
            invalid['phonemes']['ah']['source_symbol'] = 'not-a-phone'
        else:
            from opensv_train.dnni import write_vector
            write_vector(invalid_files.models['acoustic'].root.child(0, 0, 3, 2), np.array([-1, 1], np.float32))
        try:
            expand_language(invalid_files, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Accepted {broken}')
    output['invalid_specifications_rejected'] = True
    sidecar = json.loads(Path(f'{saved}.language.json').read_text())
    output['initialization'] = {'specification_sha256': sidecar['specification_sha256'],
                                'models': {role: sidecar['models'][role] for role in sidecar['models']}}
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
