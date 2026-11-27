from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from opensv_train.acoustic import TimedPhoneme, midi_to_log_f0
from opensv_train.duration import Syllable, quantize_durations
from opensv_train.pitch import PitchNote, pad_pitch_notes
from opensv_train.voice import Voice

LANGUAGE = 'vietnamese'
BEAT = 60 / 84


def lookup(words: set[str], dictionary: Path) -> dict[str, list[str]]:
    found = {}
    with dictionary.open(encoding='utf-8') as stream:
        for line in stream:
            word, *phones = line.split()
            if word in words:
                found[word] = phones
    if missing := words - set(found):
        raise SystemExit(f'not in the editor dictionary: {sorted(missing)}')
    return found


def key(word: str) -> str:
    return unicodedata.normalize('NFC', word).lower()


def render(voice: Voice, dictionary: Path, score: list[tuple[str, int, float]]) -> tuple[np.ndarray, list]:
    pronunciations = lookup({key(word) for word, _, _ in score if word != 'br'}, dictionary)
    syllables = [Syllable(LANGUAGE, ['sil'], 0.1, score[0][1])]
    syllables += [Syllable(LANGUAGE, ['br'] if word == 'br' else pronunciations[key(word)], beats * BEAT, pitch) for word, pitch, beats in score]
    syllables.append(Syllable(LANGUAGE, ['sil'], 0.1, score[-1][1]))
    durations = voice.duration.predict(syllables)
    frames = quantize_durations(durations, 0.005)
    timed = [TimedPhoneme(LANGUAGE, duration.symbol, count) for duration, count in zip(durations, frames)]
    notes = pad_pitch_notes([PitchNote(s, silence=s.phonemes == ['sil'], breath=s.phonemes == ['br']) for s in syllables[1:-1]])
    midi = voice.pitch.predict(notes, voice.duration.predict([note.syllable for note in notes]))
    times = 0.4 + (np.arange(sum(frames)) + 0.5) * 0.005
    curve = np.interp(times / 0.005, np.arange(len(midi)), midi)
    with torch.no_grad():
        acoustic = voice.acoustic(timed, torch.from_numpy(midi_to_log_f0(curve).astype(np.float32)))
        audio = voice.vocoder(acoustic.frames).samples.numpy()
    if not np.isfinite(audio).all():
        raise SystemExit('non-finite audio')
    return audio, [(duration.symbol, count * 0.005) for duration, count in zip(durations, frames)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dictionary', type=Path, required=True)
    parser.add_argument('--voice', type=Path, required=True)
    parser.add_argument('--score', type=Path, required=True, help='CSV with word,pitch,beats columns; word br is a breath')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--label', default='trained')
    parser.add_argument('--initialized', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with args.score.open(encoding='utf-8') as stream:
        score = [(row['word'], int(row['pitch']), float(row['beats'])) for row in csv.DictReader(stream)]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for label, path in ((args.label, args.voice), ('initialized', args.initialized)):
        voice = Voice.load(path)
        audio, timing = render(voice, args.dictionary, score)
        sf.write(output / f'phrase_{label}.wav', audio, voice.vocoder.sample_rate, subtype='FLOAT')
        report[label] = {'voice': str(path), 'seconds': len(audio) / voice.vocoder.sample_rate, 'peak': float(np.abs(audio).max()),
                         'phones': ' '.join(f'{symbol}:{seconds:.3f}' for symbol, seconds in timing)}
        print(label, f"{report[label]['seconds']:.2f}s peak {report[label]['peak']:.3f}")
    (output / f'phrase_{args.label}.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
