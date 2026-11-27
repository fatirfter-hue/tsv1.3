from __future__ import annotations

import csv
import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import resample_poly

from .acoustic import TimedPhoneme
from .duration import PhonemeDuration, Syllable
from .pitch import PITCH_CONTEXT_SECONDS, PitchNote

FRAME_SECONDS = 0.005
SAMPLE_RATE = 48000
REST_CONTEXT_SECONDS = 0.1
PHRASE_BREAK_SECONDS = 0.2
MAX_PHRASE_SECONDS = 30.0
MIN_SPLIT_SECONDS = 0.05
SPECIAL_PHONEMES = {"SP": "sil", "AP": "br"}
LANGUAGE_CODES = {"ja": "japanese", "zh": "mandarin", "en": "english", "yue": "cantonese", "es": "spanish", "ko": "korean", "fr": "french", "vi": "vietnamese"}
LANGUAGE_PREFIXES = {name: code for code, name in LANGUAGE_CODES.items()}
FOLDER_LANGUAGES = {**{name: name for name in LANGUAGE_CODES.values()}, **LANGUAGE_CODES, "jp": "japanese", "jpn": "japanese", "cn": "mandarin", "cmn": "mandarin",
                    "chinese": "mandarin", "eng": "english", "hk": "cantonese", "spa": "spanish", "kr": "korean", "kor": "korean", "vie": "vietnamese"}
F0_METHODS = {"praat": "praat", "rmvpe": "rmvpe-pitch-praat-voicing-5ms"}
NOTE_NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass
class Phone:
    language: str
    symbol: str
    start: float
    end: float
    word: int = -1

    @property
    def silent(self) -> bool:
        return self.symbol in ("sil", "pau")


@dataclass
class Note:
    start: float
    end: float
    pitch: float | None
    slur: bool = False
    word: int = -1

    @property
    def rest(self) -> bool:
        return self.pitch is None


@dataclass
class Utterance:
    name: str
    audio: np.ndarray
    phones: list[Phone]
    notes: list[Note] | None
    f0_times: np.ndarray
    f0_values: np.ndarray
    tuning: float = 0.0
    style: str | None = None
    speaker: str | None = None
    rap: bool = False
    train_pitch: bool = True

    def f0_at(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        voiced = self.f0_values > 0
        if not voiced.any():
            raise ValueError(f"{self.name} has no voiced frames")
        log_f0 = np.interp(times, self.f0_times[voiced], np.log(self.f0_values[voiced]))
        nearest = np.clip(np.searchsorted(self.f0_times, times), 0, len(self.f0_times) - 1)
        return np.exp(log_f0), voiced[nearest] & (np.abs(self.f0_times[nearest] - times) < 2 * FRAME_SECONDS)


@dataclass
class Phrase:

    utterance: Utterance
    start: float
    end: float
    phones: list[Phone]
    notes: list[Note] | None = None
    syllables: list[Syllable] | None = None
    syllable_targets: list[float] | None = None
    phone_frames: list[int] = field(default_factory=list)
    problem: str | None = None
    transpose: int = 0

    @property
    def frames(self) -> int:
        return sum(self.phone_frames)

    def timed_phonemes(self) -> list[TimedPhoneme]:
        return [TimedPhoneme(phone.language, phone.symbol, count) for phone, count in zip(self.phones, self.phone_frames)]

    def frame_f0(self) -> tuple[np.ndarray, np.ndarray]:
        times = self.start + (np.arange(self.frames) + 0.5) * FRAME_SECONDS
        return self.utterance.f0_at(times)

    def audio(self) -> np.ndarray:
        first = int(round(self.start * SAMPLE_RATE))
        length = self.frames * int(SAMPLE_RATE * FRAME_SECONDS)
        audio = self.utterance.audio[max(first, 0):first + length]
        return np.pad(audio, (max(-first, 0), length - len(audio) - max(-first, 0)))

    def pitch_example(self) -> tuple[list[PitchNote], list[PhonemeDuration], np.ndarray, np.ndarray] | None:
        if not self.syllables:
            return None
        score = self.notes[1:-1]
        first, last = score[0], score[-1]
        origin, stop = first.start - PITCH_CONTEXT_SECONDS, last.end + PITCH_CONTEXT_SECONDS
        language = self.phones[0].language

        def note(pitch, seconds, rest=False, breath=False, slur=False):
            symbol = "br" if breath else "sil" if rest else "a"
            return PitchNote(Syllable(language, [symbol], seconds, pitch, slur), silence=rest and not breath, breath=breath, continuation=slur, rap=self.utterance.rap and not rest)

        shift = self.transpose
        notes = [note(self.syllables[1].pitch + shift, PITCH_CONTEXT_SECONDS, rest=True)]
        for syllable, entry in zip(self.syllables[1:-1], score):
            breath = entry.rest and "br" in syllable.phonemes
            notes.append(note(syllable.pitch + shift, entry.end - entry.start, rest=entry.rest, breath=breath, slur=entry.slur))
        notes.append(note(self.syllables[-2].pitch + shift, PITCH_CONTEXT_SECONDS, rest=True))
        phonemes = []
        for index, phone in enumerate(self.phones):
            begin = origin if index == 0 else phone.start
            end = stop if index == len(self.phones) - 1 else phone.end
            phonemes.append(PhonemeDuration(phone.language, phone.symbol, 0, 0, end - begin))
        frames = int(round((stop - origin) / FRAME_SECONDS))
        times = origin + np.arange(frames) * FRAME_SECONDS
        hz, voiced = self.utterance.f0_at(times)
        inside = (times >= first.start) & (times < last.end) & (times >= 0) & (times < len(self.utterance.audio) / SAMPLE_RATE)
        midi = 69.0 + 12.0 * np.log2(hz / 440.0) - self.utterance.tuning + shift
        return notes, phonemes, midi.astype(np.float32), voiced & inside


def parse_note(name: str) -> float | None:
    if name.lower() == "rest":
        return None
    cents = 0.0
    for sign in "+-":
        if sign in name[2:]:
            name, offset = name[:2] + name[2:].split(sign)[0], name[2:].split(sign, 1)[1]
            cents = float(offset) * (1 if sign == "+" else -1)
            break
    letter, rest = name[0].upper(), name[1:]
    semitone = NOTE_NAMES[letter]
    while rest and rest[0] in "#b":
        semitone += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return 12 * (int(rest) + 1) + semitone + cents / 100.0


def read_audio(path: Path) -> np.ndarray:
    audio, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor).astype(np.float32)
    return audio


def extract_f0(audio: np.ndarray, method: str = "rmvpe", floor: float = 65.0, ceiling: float = 1100.0) -> tuple[np.ndarray, np.ndarray]:
    import parselmouth

    pitch = parselmouth.Sound(audio.astype(np.float64), SAMPLE_RATE).to_pitch_ac(time_step=FRAME_SECONDS, voicing_threshold=0.6, pitch_floor=floor, pitch_ceiling=ceiling)
    times, values = np.asarray(pitch.xs()), np.nan_to_num(pitch.selected_array["frequency"])
    if method == "praat":
        return times, values
    from . import rmvpe

    rmvpe_times, rmvpe_values = rmvpe.extract_f0(audio, SAMPLE_RATE, floor, ceiling)
    tracked = rmvpe_values > 0
    if not tracked.any():
        return times, values
    nearest = np.clip(np.searchsorted(rmvpe_times, times), 0, len(rmvpe_times) - 1)
    covered = tracked[nearest] & (np.abs(rmvpe_times[nearest] - times) <= 0.01)
    interpolated = np.exp(np.interp(times, rmvpe_times[tracked], np.log(rmvpe_values[tracked])))
    return times, np.where((values > 0) & covered, interpolated, values)


def map_phoneme(token: str, language: str, mapping: dict[str, str]) -> tuple[str, str]:
    if "/" in token:
        prefix, token = token.split("/", 1)
        language = LANGUAGE_CODES.get(prefix, prefix)
    qualified = f"{LANGUAGE_PREFIXES.get(language, language)}/{token}"
    token = mapping.get(qualified, mapping.get(token, token))
    if "/" in token:
        prefix, token = token.split("/", 1)
        language = LANGUAGE_CODES.get(prefix, prefix)
    return language, SPECIAL_PHONEMES.get(token, token)


def folder_style_language(folder: str) -> tuple[str | None, str | None]:
    parts = folder.split("/")
    if len(parts) > 2:
        raise ValueError(f"{folder}: folders go at most two deep, <vocal mode>/<language>")
    if len(parts) == 2:
        style, language = folder_style_language(parts[0])
        nested = FOLDER_LANGUAGES.get(parts[1].lower())
        if nested is None:
            raise ValueError(f"{folder}: {parts[1]!r} is not a language folder (one of {', '.join(sorted(FOLDER_LANGUAGES))})")
        if language not in (None, nested):
            raise ValueError(f"{folder}: the folder names two languages")
        return style, nested
    if folder.lower() in FOLDER_LANGUAGES:
        return None, FOLDER_LANGUAGES[folder.lower()]
    style, _, suffix = folder.rpartition(".")
    language = FOLDER_LANGUAGES.get(suffix.lower()) if style else None
    if language is None:
        style = folder
    return (None if style.lower() == "default" else style), language


def dataset_wavs(directory: Path) -> dict[str, Path]:
    root = directory / "wavs"
    return {path.relative_to(root).with_suffix("").as_posix(): path for path in sorted(root.rglob("*.wav"))}


def load_dataset(directory, language: str, phoneme_map: dict[str, str] | None = None, cache: Path | None = None, f0_range: tuple[float, float] = (65.0, 1100.0), f0_method: str = "rmvpe", rap: bool = False, skip_pitch_modes: tuple[str, ...] = ()) -> list[Utterance]:
    directory = Path(directory)
    mapping = phoneme_map or {}
    cache = cache or directory / ".opensv-cache"
    cache.mkdir(exist_ok=True)
    wavs = dataset_wavs(directory)
    stems: dict[str, list[str]] = {}
    for key in wavs:
        stems.setdefault(key.rsplit("/", 1)[-1], []).append(key)
    utterances = []
    with open(directory / "transcriptions.csv", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            name = row["name"]
            if name not in wavs:
                if len(stems.get(name, [])) != 1:
                    raise ValueError(f"{name}: {'no' if name not in stems else 'more than one'} {name}.wav in {directory / 'wavs'} or its folders; name it by its path, e.g. {(stems.get(name) or ['Soft/' + name])[0]}")
                name = stems[name][0]
            path, folder = wavs[name], name.rpartition("/")[0] or None
            style = (row.get("style") or "").strip() or None
            row_language = language
            if folder is not None:
                folder_style, folder_language = folder_style_language(folder)
                if style is not None and style != folder_style:
                    raise ValueError(f"{name}: style column says {style!r} but the recording is in {folder}/")
                style, row_language = folder_style, folder_language or language
            tokens = row["ph_seq"].split()
            durations = [float(value) for value in row["ph_dur"].split()]
            if len(tokens) != len(durations):
                raise ValueError(f"{name}: ph_seq and ph_dur lengths differ")
            boundaries = np.concatenate([[0.0], np.cumsum(durations)])
            phones = [Phone(*map_phoneme(token, row_language, mapping), float(boundaries[i]), float(boundaries[i + 1])) for i, token in enumerate(tokens)]
            notes = None
            if row.get("note_seq", "").strip() and row.get("ph_num", "").strip():
                counts = [int(v) for v in row["ph_num"].split()]
                if sum(counts) != len(phones):
                    raise ValueError(f"{name}: ph_num does not cover ph_seq")
                for word, first in enumerate(np.cumsum([0] + counts[:-1])):
                    for phone in phones[first:first + counts[word]]:
                        phone.word = word
                note_bounds = np.concatenate([[0.0], np.cumsum([float(v) for v in row["note_dur"].split()])])
                slurs = [int(v) for v in row["note_slur"].split()] if row.get("note_slur", "").strip() else None
                notes, word = [], -1
                for index, symbol in enumerate(row["note_seq"].split()):
                    slur = bool(slurs[index]) if slurs else bool(index and not _starts_word(row, index))
                    word += 0 if slur else 1
                    notes.append(Note(float(note_bounds[index]), float(note_bounds[index + 1]), parse_note(symbol), slur, word))
                if word + 1 != len(counts):
                    raise ValueError(f"{name}: {word + 1} note groups for {len(counts)} ph_num words")
            cached = cache / f"{name.replace('/', '__')}.npz"
            stored = np.load(cached) if cached.exists() else {}
            if "f0_method" in stored and str(stored["f0_method"]) == F0_METHODS[f0_method]:
                audio, times, values = stored["audio"], stored["f0_times"], stored["f0_values"]
            else:
                audio = stored["audio"] if "audio" in stored else read_audio(path)
                times, values = extract_f0(audio, f0_method, *f0_range)
                np.savez(cached, audio=audio, f0_times=times, f0_values=values, f0_method=F0_METHODS[f0_method])
            tuning = 0.0
            if notes is not None:
                tuning = tuning_offset(notes)
                for note in notes:
                    note.pitch = None if note.rest else note.pitch - tuning
            row_rap = rap or _flag(row, "rap", name)
            train_pitch = style not in skip_pitch_modes and (row.get("pitch") or "").strip().lower() != "skip"
            utterances.append(Utterance(name, audio, phones, notes, times, values, tuning, style, rap=row_rap, train_pitch=train_pitch))
    return utterances


def _flag(row: dict, column: str, name: str) -> bool:
    value = (row.get(column) or "").strip().lower()
    if value not in ("", "0", "1", "true", "false", "yes", "no"):
        raise ValueError(f"{name}: {column} column says {value!r}, expected 1 or 0")
    return value in ("1", "true", "yes")


def tuning_offset(notes: list[Note]) -> float:
    sung = [note for note in notes if not note.rest]
    phase = sum((note.end - note.start) * np.exp(2j * np.pi * note.pitch) for note in sung)
    return float(np.angle(phase) / (2 * np.pi)) if sung and abs(phase) > 0 else 0.0


def _starts_word(row: dict, note_index: int) -> bool:
    word_bounds = np.cumsum([0.0] + _word_durations(row))
    note_bounds = np.cumsum([0.0] + [float(v) for v in row["note_dur"].split()])
    return bool(np.min(np.abs(word_bounds - note_bounds[note_index])) < 1e-4)


def _word_durations(row: dict) -> list[float]:
    durations = [float(v) for v in row["ph_dur"].split()]
    counts = [int(v) for v in row["ph_num"].split()]
    words, position = [], 0
    for count in counts:
        words.append(sum(durations[position:position + count]))
        position += count
    return words


def quantize(boundaries: np.ndarray) -> list[int]:
    counts, previous = [], 0
    for boundary in boundaries[1:]:
        frame = max(previous + 1, int(round((boundary - boundaries[0]) / FRAME_SECONDS)))
        counts.append(frame - previous)
        previous = frame
    return counts


def make_phrases(utterance: Utterance) -> list[Phrase]:
    phones = utterance.phones
    breaks = [index for index, phone in enumerate(phones) if phone.silent and phone.end - phone.start >= PHRASE_BREAK_SECONDS]
    edges = [-1] + breaks + [len(phones)]
    pending = list(zip(edges, edges[1:]))
    while pending:
        left, right = pending.pop()
        if right - left < 2 or phones[right - 1].end - phones[left + 1].start <= MAX_PHRASE_SECONDS:
            continue
        gaps = [index for index in range(left + 2, right - 1) if phones[index].silent and phones[index].end - phones[index].start >= MIN_SPLIT_SECONDS]
        if gaps:
            longest = max(gaps, key=lambda index: phones[index].end - phones[index].start)
            edges.append(longest)
            pending += [(left, longest), (longest, right)]
    edges.sort()
    phrases = []
    for left, right in zip(edges, edges[1:]):
        inner = phones[left + 1:right]
        while inner and inner[0].silent:
            inner = inner[1:]
        while inner and inner[-1].silent:
            inner = inner[:-1]
        if not inner:
            continue
        language = inner[0].language
        onset = _first_nucleus_time(inner, utterance)
        start = min(onset - REST_CONTEXT_SECONDS, inner[0].start - 0.02)
        end = inner[-1].end + REST_CONTEXT_SECONDS
        tiled = [Phone(language, "sil", start, inner[0].start), *inner, Phone(language, "sil", inner[-1].end, end)]
        boundaries = np.array([tiled[0].start] + [phone.end for phone in tiled])
        phrase = Phrase(utterance, start, end, tiled, phone_frames=quantize(boundaries))
        if utterance.notes is not None:
            try:
                _attach_notes(phrase)
            except ValueError as error:
                phrase.problem = str(error)
        phrases.append(phrase)
    return phrases


def _first_nucleus_time(phones: list[Phone], utterance: Utterance) -> float:
    if utterance.notes:
        words = {phone.word for phone in phones}
        sung = [note for note in utterance.notes if not note.rest and note.word in words]
        if sung:
            return min(phone.start for phone in phones if phone.word == sung[0].word)
    return phones[0].start


def _attach_notes(phrase: Phrase) -> None:
    inner = phrase.phones[1:-1]
    notes_of = {}
    for note in phrase.utterance.notes:
        notes_of.setdefault(note.word, []).append(note)
    words = []
    for phone in inner:
        if not words or words[-1][0] != phone.word:
            words.append((phone.word, []))
        words[-1][1].append(phone)
    scored = [index for index, (word, members) in enumerate(words) if members[0].symbol == "br" or any(not note.rest for note in notes_of.get(word, []))]
    sung = [note for word, _ in words for note in notes_of.get(word, []) if not note.rest]
    if not scored or not sung:
        raise ValueError(f"{phrase.utterance.name}: phrase has no sung notes")
    language = phrase.phones[0].language
    leading = [phone for _, members in words[:scored[0]] for phone in members]
    pitch = int(round(sung[0].pitch))
    syllables = [Syllable(language, ["sil"] + [p.symbol for p in leading], REST_CONTEXT_SECONDS, pitch, languages=[language] + [p.language for p in leading])]
    targets = [REST_CONTEXT_SECONDS - sum(p.end - p.start for p in leading)] + [p.end - p.start for p in leading]
    onset = notes_of[words[scored[0]][0]][0].start
    timeline = [Note(onset - REST_CONTEXT_SECONDS, onset, None)]
    for word, members in words[scored[0]:]:
        notes = notes_of[word]
        for position, note in enumerate(notes):
            pitch = pitch if note.rest else int(round(note.pitch))
            if len(notes) == 1:
                chosen, seconds = members, [p.end - p.start for p in members]
            else:
                nucleus = members[0]
                portion = min(nucleus.end, note.end) - max(nucleus.start, note.start)
                final = position == len(notes) - 1
                chosen = members if final else [nucleus]
                seconds = [portion] + ([p.end - p.start for p in members[1:]] if final else [])
            symbols = [p.symbol for p in chosen]
            syllables.append(Syllable(language, symbols, note.end - note.start, pitch, note.slur, [p.language for p in chosen]))
            targets.extend(seconds)
            timeline.append(note)
    last = timeline[-1]
    syllables.append(Syllable(language, ["sil"], REST_CONTEXT_SECONDS, pitch))
    targets.append(REST_CONTEXT_SECONDS)
    timeline.append(Note(last.end, last.end + REST_CONTEXT_SECONDS, None))
    phrase.notes = timeline
    phrase.syllables = syllables
    phrase.syllable_targets = [max(target, FRAME_SECONDS) for target in targets]


def transposed(phrases: list[Phrase], shifts: list[int]) -> list[Phrase]:
    return [dataclasses.replace(phrase, transpose=shift) for shift in shifts for phrase in phrases if phrase.syllables]


def split(phrases: list[Phrase], validation: float, seed: int = 0) -> tuple[list[Phrase], list[Phrase]]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(phrases))
    if validation >= 1:
        count = min(int(validation), max(1, len(phrases) // 4), len(phrases) - 1)
    else:
        count = max(1, int(round(len(phrases) * validation))) if len(phrases) > 1 and validation > 0 else 0
    held = set(order[:count].tolist())
    return [p for i, p in enumerate(phrases) if i not in held], [p for i, p in enumerate(phrases) if i in held]


def split_recordings(phrases: list[Phrase], validation: float, seed: int = 0) -> tuple[list[Phrase], list[Phrase]]:
    """Keep every phrase from a recording on the same side of validation."""
    recordings = list(dict.fromkeys((p.utterance.speaker, p.utterance.name) for p in phrases))
    _, held = split(recordings, validation, seed)
    held = set(held)
    return ([p for p in phrases if (p.utterance.speaker, p.utterance.name) not in held],
            [p for p in phrases if (p.utterance.speaker, p.utterance.name) in held])


def read_phoneme_map(path) -> dict[str, str]:
    return json.loads(Path(path).read_text("utf-8")) if path else {}


def word_spans(tokens: list[str], vowels: set[str]) -> list[int]:
    spans = []
    for token in tokens:
        if not spans or token in ("SP", "AP") or token in vowels:
            spans.append(1)
        else:
            spans[-1] += 1
    return spans


def read_lab(path: Path) -> list[tuple[int, int, str]]:
    return [(int(start), int(end), symbol) for start, end, symbol in (line.split() for line in Path(path).read_text("utf-8").splitlines() if line.strip())]


Recording = tuple[str, Path, list[tuple[int, int, str]], str | None]


def lab_recordings(labs, wavs, folder: str | None = None) -> list[Recording]:
    labs, wavs = Path(labs), Path(wavs)
    return [(lab.stem, wavs / f"{lab.stem}.wav", read_lab(lab), folder) for lab in sorted(labs.glob("*.lab")) if (wavs / f"{lab.stem}.wav").exists()]


def corpus_recordings(corpus) -> list[Recording]:
    corpus = Path(corpus)
    if corpus.suffix == ".json":
        return [(entry["id"], Path(entry["wav"]), [(label["start_100ns"], label["end_100ns"], label["phoneme"]) for label in entry["labels"]], None)
                for entry in json.loads(corpus.read_text("utf-8"))["recordings"]]
    return _folder_recordings(corpus, None)


def _folder_recordings(directory: Path, folder: str | None) -> list[Recording]:
    if (directory / "lab").is_dir():
        return lab_recordings(directory / "lab", directory / "wav", folder)
    recordings = lab_recordings(directory, directory, folder)
    for child in sorted(path for path in directory.iterdir() if path.is_dir() and not path.name.startswith(".")):
        recordings += _folder_recordings(child, child.name if folder is None else f"{folder}/{child.name}")
    return recordings


def import_labels(recordings: list[Recording], output: Path, mapping: dict[str, str], vowels: dict[str | None, set[str]] | None = None) -> list[str]:
    import shutil

    output = Path(output)
    rows, notes = [], []
    for name, wav, entries, folder in recordings:
        for previous, current in zip(entries, entries[1:]):
            if previous[1] != current[0]:
                raise ValueError(f"{name}.lab: gap or overlap at {int(current[0]) / 1e7:.3f}s")
        symbols = [mapping.get(symbol, symbol) for _, _, symbol in entries]
        tokens = [{"pau": "SP", "sil": "SP", "br": "AP"}.get(symbol, symbol) for symbol in symbols]
        durations = [(int(end) - int(start)) / 1e7 for start, end, _ in entries]
        rows.append({"name": name, "ph_seq": " ".join(tokens), "ph_dur": " ".join(f"{value:.7f}" for value in durations)})
        language = folder_style_language(folder)[1] if folder else None
        if vowels is not None:
            rows[-1]["ph_num"] = " ".join(str(count) for count in word_spans(tokens, vowels[language]))
        if language is not None:
            rows[-1]["ph_seq"] = " ".join(token if token in ("SP", "AP") else f"{LANGUAGE_PREFIXES[language]}/{token}" for token in tokens)
        if folder is not None:
            rows[-1]["name"] = name = f"{folder}/{name}"
        notes.append(f"{name}: {len(entries)} phonemes, {sum(durations):.1f}s")
        target = output / "wavs" / f"{name}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(wav, target)
    with open(output / "transcriptions.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return notes


def read_dictionary(path) -> dict[str, list[str]]:
    entries = {}
    for line in Path(path).read_text("utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            entries[parts[0]] = parts[1:]
    return entries


def convert_dictionary(source: Path, output: Path, source_dictionary: dict[str, list[str]], target_dictionary: dict[str, list[str]], nuclei: set[str], coda_share: float = 0.3) -> tuple[int, dict[str, int]]:
    source, output = Path(source), Path(output)
    spellings = {tuple(phones): syllable for syllable, phones in source_dictionary.items()}
    longest = max(len(phones) for phones in spellings)
    finals = {phones[-1] for phones in source_dictionary.values()}
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "wavs").exists():
        (output / "wavs").symlink_to((source / "wavs").resolve())
    unknown: dict[str, int] = {}
    rows = []
    with open(source / "transcriptions.csv", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            tokens = row["ph_seq"].split()
            durations = [float(value) for value in row["ph_dur"].split()]
            symbols, seconds = [], []
            index = 0
            while index < len(tokens):
                if tokens[index] in ("SP", "AP"):
                    symbols.append(tokens[index])
                    seconds.append(durations[index])
                    index += 1
                    continue
                for size in range(min(longest, len(tokens) - index), 0, -1):
                    syllable = spellings.get(tuple(tokens[index:index + size]))
                    if syllable is not None and syllable in target_dictionary:
                        break
                else:
                    unknown[tokens[index]] = unknown.get(tokens[index], 0) + 1
                    syllable, size = None, 1
                if syllable is None:
                    symbols.append(tokens[index])
                    seconds.append(durations[index])
                    index += 1
                    continue
                group = tokens[index:index + size]
                times = durations[index:index + size]
                split = next(position for position, phone in enumerate(group) if phone in finals)
                onset_time, rhyme_time = sum(times[:split]), sum(times[split:])
                target = target_dictionary[syllable]
                nucleus = next(position for position, phone in enumerate(target) if phone in nuclei)
                onset, codas = target[:nucleus], target[nucleus + 1:]
                symbols.extend(target)
                if onset:
                    seconds.extend([onset_time / len(onset)] * len(onset))
                    nucleus_time = rhyme_time
                else:
                    nucleus_time = rhyme_time + onset_time
                coda_time = rhyme_time * coda_share if codas else 0.0
                seconds.append(nucleus_time - coda_time)
                seconds.extend([coda_time / len(codas)] * len(codas) if codas else [])
                index += size
            rows.append({"name": row["name"], "ph_seq": " ".join(symbols), "ph_dur": " ".join(f"{value:.6f}" for value in seconds)})
    with open(output / "transcriptions.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["name", "ph_seq", "ph_dur"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), unknown
