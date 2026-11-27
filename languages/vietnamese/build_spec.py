from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'languages/vietnamese/vietnamese.json'
PREFIX = 'vi/'
SHARED_PHONES = {'Q': 'cl', 'vf': 'cl', 'exh': 'sil'}
SPECIAL = {'SP', 'AP'}

SEEDS = {
    'b': ('english', 'b', 'stop'), 'ch': ('mandarin', 'ts\\', 'affricate'),
    'd': ('english', 'd', 'stop'), 'g': ('english', 'g', 'stop'),
    'h': ('cantonese', 'h', 'fricative'), 'k': ('mandarin', 'k', 'stop'),
    'kh': ('mandarin', 'x', 'fricative'), 'l': ('mandarin', 'l', 'liquid'),
    'm': ('mandarin', 'm', 'nasal'), 'n': ('mandarin', 'n', 'nasal'),
    'ng': ('cantonese', 'N', 'nasal'), 'nh': ('spanish', 'J', 'nasal'),
    'p': ('mandarin', 'p', 'stop'), 'ph': ('mandarin', 'f', 'fricative'),
    's': ('mandarin', 's`', 'fricative'), 't': ('mandarin', 't', 'stop'),
    'th': ('mandarin', 'th', 'stop'), 'tr': ('mandarin', 'ts`', 'affricate'),
    'v': ('english', 'v', 'fricative'), 'w': ('mandarin', 'w', 'semivowel'),
    'x': ('mandarin', 's', 'fricative'), 'y': ('mandarin', 'j', 'semivowel'),
    'z': ('english', 'z', 'fricative'),
    'CH': ('cantonese', ':k_}', 'coda'), 'K': ('cantonese', ':k_}', 'coda'),
    'M': ('cantonese', ':m', 'coda'), 'N': ('cantonese', ':n', 'coda'),
    'NG': ('cantonese', ':N', 'coda'), 'NH': ('cantonese', ':N', 'coda'),
    'P': ('cantonese', ':p_}', 'coda'), 'T': ('cantonese', ':t_}', 'coda'),
    'W': ('cantonese', ':u', 'coda'), 'Y': ('cantonese', ':i', 'coda'),
    'a': ('cantonese', 'a', 'vowel'), 'ah': ('mandarin', '@', 'vowel'),
    'e': ('cantonese', 'e', 'vowel'), 'eh': ('cantonese', 'E', 'vowel'),
    'i': ('mandarin', 'i', 'vowel'), 'o': ('cantonese', 'o', 'vowel'),
    'ao': ('cantonese', 'O', 'vowel'), 'u': ('mandarin', 'u', 'vowel'),
    'eu': ('korean', 'M', 'vowel'), 'ax': ('english', 'ax', 'vowel'),
}


def dsdict_symbols(dsdict: Path) -> set[str]:
    document = yaml.load(dsdict.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    return {entry['symbol'] for entry in document['symbols']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dsdict', type=Path, required=True)
    args = parser.parse_args()
    symbols = dsdict_symbols(args.dsdict)
    expected = {PREFIX + symbol for symbol in SEEDS} | set(SHARED_PHONES) | SPECIAL
    if symbols != expected:
        raise SystemExit(f'dsdict symbols differ from SEEDS: missing={sorted(symbols - expected)} unused={sorted(expected - symbols)}')
    phonemes = {symbol: {'source_language': language, 'source_symbol': source, 'category': category}
                for symbol, (language, source, category) in SEEDS.items()}
    for name in ('cl', 'sil', 'br'):
        phonemes[name] = {'source_language': 'mandarin', 'source_symbol': name, 'share': True}
    specification = {
        'name': 'vietnamese-xsampa-phones',
        'unified_prefix': 'VI_',
        'language_initialization': 'cantonese',
        'status': ('dsdict-vi inventory with the vi/ prefix stripped; every vi/ symbol is a distinct Vietnamese phone seeded from a '
                   'documented stock phone; finals use the Cantonese coda convention; Q/vf map to the shared closure cl, exh to the '
                   'shared silence sil, SP/AP to sil/br; language embedding from Cantonese, whose syllable shape (onset, long/short '
                   'vowels, unreleased -p/-t/-k, nasal and -i/-u codas, lexical tone) is closest to Vietnamese'),
        'phonemes': phonemes,
    }
    OUTPUT.write_text(json.dumps(specification, indent=2, ensure_ascii=False) + '\n')
    print(f'wrote {OUTPUT}: {len(SEEDS)} Vietnamese phones + cl/sil/br; mapped {SHARED_PHONES}')


if __name__ == '__main__':
    main()
