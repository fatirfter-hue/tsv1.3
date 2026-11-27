from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'languages/french/millefeuille.json'

ORDER = [
    'ah', 'eh', 'ae', 'ee', 'oe', 'ih', 'oh', 'oo', 'ou', 'uh', 'en', 'in', 'un', 'on',
    'b', 'd', 'f', 'g', 'k', 'l', 'm', 'n', 'p', 'r', 's', 'sh', 't', 'v', 'z', 'j',
    'y', 'w', 'uy', 'ng', 'rr', 'rx',
    'ax', 'ay', 'ey', 'ow', 'aa', 'ae1', 'ah1', 'ao', 'eh1', 'er', 'ih1', 'iy', 'oy', 'uh1', 'uw', 'aw',
    'tr', 'tx', 'dh', 'dr', 'h', 'th', 'ch', 'rh', 'dx', 'jh',
    'a', 'i', 'e', 'o', 'u', 'nn', 'dz', 'ts',
    'q', 'vf', 'cl', 'axh', 'ctrash', 'vtrash',
]

SEEDS = {
    'ah': ('spanish', 'a'), 'eh': ('spanish', 'e'), 'ae': ('english', 'eh'),
    'ee': ('cantonese', '9'), 'oe': ('cantonese', '9'), 'ih': ('mandarin', 'i'),
    'oh': ('spanish', 'o'), 'oo': ('cantonese', 'O'), 'ou': ('spanish', 'u'),
    'uh': ('mandarin', 'y'), 'en': ('mandarin', 'A'), 'in': ('english', 'eh'),
    'un': ('cantonese', '9'), 'on': ('cantonese', 'O'),
    'b': ('spanish', 'b'), 'd': ('spanish', 'd'), 'f': ('spanish', 'f'),
    'g': ('spanish', 'g'), 'k': ('spanish', 'k'), 'l': ('spanish', 'l'),
    'm': ('spanish', 'm'), 'n': ('spanish', 'n'), 'p': ('spanish', 'p'),
    'r': ('mandarin', 'x'), 's': ('spanish', 's'), 'sh': ('english', 'sh'),
    't': ('spanish', 't'), 'v': ('english', 'v'), 'z': ('english', 'z'),
    'j': ('english', 'zh'), 'y': ('mandarin', 'j'), 'w': ('spanish', 'U'),
    'uy': ('mandarin', 'y'), 'ng': ('english', 'ng'), 'rr': ('spanish', 'rr'),
    'rx': ('spanish', 'rr'),
    'ax': ('english', 'ax'), 'ay': ('english', 'ay'), 'ey': ('english', 'ey'),
    'ow': ('english', 'ow'), 'aa': ('english', 'aa'), 'ae1': ('english', 'ae'),
    'ah1': ('english', 'ah'), 'ao': ('english', 'ao'), 'eh1': ('english', 'er'),
    'er': ('english', 'er'), 'ih1': ('english', 'ih'), 'iy': ('english', 'iy'),
    'oy': ('english', 'oy'), 'uh1': ('english', 'uh'), 'uw': ('english', 'uw'),
    'aw': ('english', 'aw'),
    'tr': ('english', 'tr'), 'tx': ('spanish', 't'), 'dh': ('english', 'dh'),
    'dr': ('english', 'dr'), 'h': ('english', 'hh'), 'th': ('english', 'th'),
    'ch': ('english', 'ch'), 'rh': ('english', 'r'), 'dx': ('english', 'dx'),
    'jh': ('english', 'jh'),
    'a': ('japanese', 'a'), 'i': ('japanese', 'i'), 'e': ('japanese', 'e'),
    'o': ('japanese', 'o'), 'u': ('japanese', 'u'), 'nn': ('japanese', 'N'),
    'dz': ('japanese', 'z'), 'ts': ('japanese', 'ts'),
    'q': ('mandarin', 'cl'), 'vf': ('english', 'ax'), 'cl': ('mandarin', 'cl'),
    'axh': ('english', 'hh'), 'ctrash': ('spanish', 't'), 'vtrash': ('mandarin', 'a'),
}

CATEGORY_OVERRIDES = {
    'uy': 'semivowel',
    'r': 'liquid',
    'rr': 'liquid',
    'rx': 'liquid',
    'rh': 'liquid',
    'vf': 'liquid',
    'axh': 'liquid',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dsdict', type=Path, required=True)
    args = parser.parse_args()
    document = yaml.safe_load(args.dsdict.read_text())
    types = {entry['symbol']: entry['type'] for entry in document['symbols']}
    missing = [symbol for symbol in ORDER if symbol not in types]
    extra = sorted(set(types) - set(ORDER))
    if missing or extra != ['AP', 'SP']:
        raise SystemExit(f'ORDER does not match dsdict symbols: missing={missing} extra={extra}')
    phonemes = {}
    for symbol in ORDER:
        language, source = SEEDS[symbol]
        entry = {'source_language': language, 'source_symbol': source}
        entry['category'] = CATEGORY_OVERRIDES.get(symbol, types[symbol])
        phonemes[symbol] = entry
    for name, source in (('sil', 'sil'), ('br', 'br')):
        phonemes[name] = {'source_language': 'mandarin', 'source_symbol': source, 'share': True}
    specification = {
        'name': 'french-millefeuille-phones',
        'unified_prefix': 'FR_',
        'language_initialization': 'spanish',
        'status': 'Millefeuille inventory; every symbol is a distinct French phone seeded from a documented stock phone; SP/AP use the shared silence/breath phones',
        'phonemes': phonemes,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(specification, indent=2, ensure_ascii=False) + '\n')
    print(f'wrote {OUTPUT}: {len(phonemes)} entries ({len(ORDER)} Millefeuille symbols + exh + sil/br shares)')


if __name__ == '__main__':
    main()
