from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / 'languages/french/millefeuille.json'

EDITOR_CATEGORIES = {'breath': 'silence', 'silence': 'silence'}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dsdict', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    spec = json.loads(SPEC.read_text())
    phonemes = spec['phonemes']
    symbols = list(phonemes)

    phones_file = output / 'french-xsampa-phones.txt'
    lines = []
    for symbol, entry in phonemes.items():
        category = entry.get('category', {'sil': 'silence', 'br': 'breath'}.get(symbol))
        category = EDITOR_CATEGORIES.get(category, category)
        lines.append(f'{symbol} {category}\n')
    phones_file.write_text(''.join(lines))

    dictionary = yaml.safe_load(args.dsdict.read_text())
    symbol_set = set(symbols)
    entries = 0
    skipped_unknown = 0
    skipped_shape = 0
    seen = set()
    dict_file = output / 'french-xsampa-dict.txt'
    with dict_file.open('w', encoding='utf-8') as stream:
        for entry in dictionary['entries']:
            grapheme = str(entry.get('grapheme', '')).strip().lower()
            phones = entry.get('phonemes')
            if not grapheme or any(character.isspace() for character in grapheme) or not phones:
                skipped_shape += 1
                continue
            if grapheme in seen:
                continue
            if any(phone not in symbol_set for phone in phones):
                skipped_unknown += 1
                continue
            seen.add(grapheme)
            stream.write(grapheme + ' ' + ' '.join(phones) + '\n')
            entries += 1

    files = {'french-xsampa-phones.txt': phones_file, 'french-xsampa-dict.txt': dict_file}
    manifest = {
        'language': 'french',
        'phoneset': 'xsampa',
        'model_phone_set': spec['name'],
        'specification_sha256': sha256(SPEC),
        'dsdict_sha256': sha256(args.dsdict),
        'phone_count': len(symbols),
        'dictionary_entries': entries,
        'dictionary_skipped_unknown_symbols': skipped_unknown,
        'dictionary_skipped_shape': skipped_shape,
        'jsm': 'absent: the Millefeuille inventory ships no JSM model; the engine JSM resource getter returns an empty name and unknown words fall back to engine defaults',
        'files': {name: sha256(path) for name, path in files.items()},
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'phones': len(symbols), 'dictionary_entries': entries,
                      'skipped_unknown': skipped_unknown, 'skipped_shape': skipped_shape,
                      'output': str(output)}, indent=1))


if __name__ == '__main__':
    main()
