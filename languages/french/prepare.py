from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from opensv_train.common import find_language
from opensv_train.data import word_spans
from opensv_train.voice import Voice

MAPPING = {'pau': 'SP', 'sil': 'SP', 'br': 'AP'}
SHORT_SECONDS = 0.01


def merge_short(symbols: list[str], durations: list[float]) -> tuple[list[str], list[float], int]:
    merged_symbols, merged_durations = [], []
    pending, merged = 0.0, 0
    for symbol, duration in zip(symbols, durations):
        if duration < SHORT_SECONDS:
            pending += duration
            merged += 1
            continue
        merged_symbols.append(symbol)
        merged_durations.append(duration + pending)
        pending = 0.0
    if pending:
        merged_durations[-1] += pending
    return merged_symbols, merged_durations, merged


def recordings(directory: Path) -> list[tuple[str, str, Path, Path]]:
    pairs = sorted((lab.relative_to(directory), lab) for lab in directory.rglob('*.lab'))
    return [(relative.parent.as_posix() if relative.parent != Path('.') else 'default', relative.stem, lab, lab.with_suffix('.wav'))
            for relative, lab in pairs if lab.with_suffix('.wav').exists()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--voice', type=Path, required=True, help='initialized voice with the French phone set')
    parser.add_argument('--speaker', action='append', required=True, metavar='NAME=DIR', help='folder of .lab/.wav pairs; subfolders become vocal modes')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    speakers = dict(item.split('=', 1) for item in args.speaker)
    phone_sets = Voice.load(args.voice).acoustic.phone_sets
    table = phone_sets[find_language(phone_sets, 'french')]
    vowels = {symbol for symbol, category in zip(table.symbols, table.categories) if category in ('vowel', 'diphthong')}
    known = set(table.symbols) | {'SP', 'AP'}
    report = {}
    for speaker, source in speakers.items():
        dataset = args.output / speaker
        (dataset / 'wavs').mkdir(parents=True, exist_ok=True)
        rows = []
        inventory = Counter()
        problems = []
        seconds = 0.0
        short_merged = 0
        for folder, name, lab, wav in recordings(Path(source)):
            entries = [line.split() for line in lab.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
            symbols = []
            for start, end, symbol in entries:
                token = MAPPING.get(symbol, symbol)
                if '/' in token:
                    problems.append(f'{name}: refusing to route language-prefixed token {symbol!r}')
                elif token not in known:
                    problems.append(f'{name}: unknown token {symbol!r}')
                symbols.append(token)
            inventory.update(entry[2] for entry in entries)
            durations = [(int(end) - int(start)) / 1e7 for start, end, _ in entries]
            symbols, durations, removed = merge_short(symbols, durations)
            short_merged += removed
            info = sf.info(str(wav))
            seconds += info.duration
            target_name = f'{folder}/{name}'
            row = {'name': target_name, 'ph_seq': ' '.join(symbols), 'ph_dur': ' '.join(f'{value:.7f}' for value in durations),
                   'ph_num': ' '.join(str(count) for count in word_spans(symbols, vowels))}
            rows.append(row)
            link = dataset / 'wavs' / f'{target_name}.wav'
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink() or link.exists():
                raise ValueError(f'exists: {link}')
            os.symlink(os.path.relpath(wav.resolve(), link.parent), link)
        if problems:
            raise SystemExit('\n'.join(problems))
        with (dataset / 'transcriptions.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['name', 'ph_seq', 'ph_dur', 'ph_num'])
            writer.writeheader()
            writer.writerows(rows)
        modes_present = sorted({row['name'].rpartition('/')[0] for row in rows if '/' in row['name']} | {'default'})
        report[speaker] = {'recordings': len(rows), 'seconds': seconds, 'modes': modes_present,
                           'short_phones_merged': short_merged, 'labels': dict(inventory)}
        print(f"{speaker}: {len(rows)} recordings, {seconds / 60:.1f} min, modes {modes_present}, merged {short_merged} sub-10ms fragments")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print('wrote', args.output / 'audit.json')


if __name__ == '__main__':
    main()
