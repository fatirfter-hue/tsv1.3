from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_spec import OUTPUT as SPEC, PREFIX, SHARED_PHONES

EDITOR_CATEGORIES = {'breath': 'silence', 'silence': 'silence'}
STOCK_CATEGORIES = {'cl': 'stop', 'sil': 'silence', 'br': 'breath'}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dsdict', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    (output / 'clf-data').mkdir(parents=True, exist_ok=True)

    spec = json.loads(SPEC.read_text())
    phonemes = spec['phonemes']
    phones_file = output / 'clf-data/vietnamese-xsampa-phones.txt'
    lines = []
    for symbol, entry in phonemes.items():
        category = entry.get('category', STOCK_CATEGORIES.get(symbol))
        lines.append(f'{symbol} {EDITOR_CATEGORIES.get(category, category)}\n')
    phones_file.write_text(''.join(lines))

    document = yaml.load(args.dsdict.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    seen = set()
    entries = skipped_global = 0
    dict_file = output / 'clf-data/vietnamese-xsampa-dict.txt'
    with dict_file.open('w', encoding='utf-8') as stream:
        for entry in document['entries']:
            if not any(phone.startswith(PREFIX) for phone in entry['phonemes']):
                skipped_global += 1
                continue
            grapheme = unicodedata.normalize('NFC', entry['grapheme'].strip()).lower()
            if grapheme in seen:
                continue
            phones = [SHARED_PHONES.get(phone, phone.removeprefix(PREFIX)) for phone in entry['phonemes']]
            if any(phone not in phonemes for phone in phones) or not grapheme.isalpha():
                raise SystemExit(f'unexpected dsdict entry: {entry}')
            seen.add(grapheme)
            stream.write(grapheme + ' ' + ' '.join(phones) + '\n')
            entries += 1

    files = {path.relative_to(output).as_posix(): path for path in (phones_file, dict_file)}
    manifest = {
        'language': 'vietnamese',
        'phoneset': 'xsampa',
        'inventory': 'dsdict-vi (vi/ prefix stripped; Q/vf -> cl, exh -> sil)',
        'model_phone_set': spec['name'],
        'specification_sha256': sha256(SPEC),
        'dsdict_sha256': sha256(args.dsdict),
        'phone_count': len(phonemes),
        'dictionary_entries': entries,
        'dictionary_skipped_global_aliases': skipped_global,
        'jsm': 'absent: no Vietnamese JSM model; the adapter getter returns an empty name',
        'files': {name: sha256(path) for name, path in files.items()},
    }
    (output / 'language.json').write_text(json.dumps(spec, indent=2, ensure_ascii=False) + '\n')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({key: manifest[key] for key in ('phone_count', 'dictionary_entries', 'dictionary_skipped_global_aliases')} | {'output': str(output)}, indent=1))


if __name__ == '__main__':
    main()
