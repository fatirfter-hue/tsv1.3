from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from build_spec import SHARED_PHONES
from opensv_train.data import read_lab, word_spans

SPEC = ROOT / 'languages/vietnamese/vietnamese.json'
SHORT_SECONDS = 0.01
DATASET_NAMES = {'sil': 'SP', 'br': 'AP'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', type=Path, required=True, help='folder of .lab/.wav pairs')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    CORPUS, OUTPUT = args.corpus, args.output
    spec = json.loads(SPEC.read_text())
    known = set(spec['phonemes']) - {'sil', 'br'} | {'SP', 'AP'}
    vowels = {symbol for symbol, entry in spec['phonemes'].items() if entry.get('category') == 'vowel'}
    (OUTPUT / 'wavs').mkdir(parents=True, exist_ok=True)
    rows, audit, merged = [], Counter(), 0
    for lab in sorted(CORPUS.glob('*.lab')):
        wav = lab.with_suffix('.wav')
        if not wav.exists():
            continue
        symbols, durations, pending = [], [], 0.0
        for start, end, label in read_lab(lab):
            symbol = DATASET_NAMES.get(SHARED_PHONES.get(label), SHARED_PHONES.get(label, label))
            if label != symbol:
                audit[f'{label} -> {symbol}'] += 1
            if symbol not in known:
                raise SystemExit(f'{lab.name}: unknown label {label!r}')
            duration = (end - start) / 1e7
            if duration < SHORT_SECONDS:
                pending += duration
                merged += 1
                continue
            if symbols and symbol == 'SP' and symbols[-1] == 'SP':
                durations[-1] += duration + pending
            else:
                symbols.append(symbol)
                durations.append(duration + pending)
            pending = 0.0
        durations[-1] += pending
        rows.append({'name': lab.stem, 'ph_seq': ' '.join(symbols), 'ph_dur': ' '.join(f'{value:.7f}' for value in durations),
                     'ph_num': ' '.join(str(count) for count in word_spans(symbols, vowels))})
        link = OUTPUT / 'wavs' / wav.name
        if not link.is_symlink():
            os.symlink(os.path.relpath(wav.resolve(), link.parent), link)
    with (OUTPUT / 'transcriptions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['name', 'ph_seq', 'ph_dur', 'ph_num'])
        writer.writeheader()
        writer.writerows(rows)
    phones = Counter(phone for row in rows for phone in row['ph_seq'].split())
    (OUTPUT / 'audit.json').write_text(json.dumps({'recordings': len(rows), 'conversions': dict(audit), 'short_fragments_merged': merged,
                                                    'phones': dict(phones.most_common()), 'untrained_phones': sorted(known - set(phones))}, indent=2) + '\n')
    print(f'{len(rows)} recordings; conversions {dict(audit)}; merged {merged} sub-10ms fragments; untrained {sorted(known - set(phones))}')


if __name__ == '__main__':
    main()
