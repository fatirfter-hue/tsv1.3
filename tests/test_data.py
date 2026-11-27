import numpy as np
import pytest
import soundfile

from opensv_train.data import import_labels, load_dataset, make_phrases, parse_note
from opensv_train.synthetic import random_phrase, render_dataset
from opensv_train.voice import Voice


def test_note_names():
    assert [parse_note(n) for n in ("C4", "A4", "D#5", "Eb3", "A4+50", "rest")] == [60, 69, 75, 51, 69.5, None]


def test_rendered_dataset_reconstructs_the_teachers_inputs(voice_path, tmp_path):
    teacher = Voice.load(voice_path)
    render_dataset(teacher, tmp_path, phrases=3, seed=5, log=lambda message: None)
    rng = np.random.default_rng(5)
    originals = [random_phrase(teacher.duration.phone_sets, "japanese", rng) for _ in range(3)]
    for utterance, original in zip(load_dataset(tmp_path, "japanese"), originals):
        (phrase,) = make_phrases(utterance)
        assert phrase.problem is None
        rebuilt, expected = teacher.duration.prepare(phrase.syllables), teacher.duration.prepare(original)
        assert [(first, end) for first, end, _ in rebuilt.intervals] == [(first, end) for first, end, _ in expected.intervals]
        assert [d.symbol for d in rebuilt.phonemes] == [d.symbol for d in expected.phonemes]
        teacher_seconds = [d.seconds for d in teacher.duration.predict(original)]
        assert np.abs(np.array(phrase.syllable_targets) - teacher_seconds).max() <= 0.0051
        assert len(phrase.audio()) == phrase.frames * 240
        notes, phonemes, midi, mask = phrase.pitch_example()
        assert len(notes) == len(original)
        assert abs(sum(p.seconds for p in phonemes) - len(midi) * 0.005) < 0.01
        assert 0.3 < mask.mean() < 1.0


def test_lab_import(tmp_path):
    from opensv_train.data import corpus_recordings

    (tmp_path / "lab").mkdir()
    (tmp_path / "wav").mkdir()
    (tmp_path / "lab" / "song.lab").write_text("0 3000000 pau\n3000000 4000000 k\n4000000 6500000 a\n6500000 7300000 vf\n7300000 9000000 i\n9000000 12000000 br\n")
    soundfile.write(str(tmp_path / "wav" / "song.wav"), np.zeros(int(1.2 * 44100), dtype=np.float32), 44100)
    import_labels(corpus_recordings(tmp_path), tmp_path / "dataset", {"vf": "cl"})
    rows = (tmp_path / "dataset" / "transcriptions.csv").read_text().splitlines()
    assert rows[1].startswith("song,SP k a cl i AP,0.3000000 0.1000000 0.2500000 0.0800000 0.1700000 0.3000000")

    (tmp_path / "lab" / "gap.lab").write_text("0 1000 a\n2000 3000 i\n")
    soundfile.write(str(tmp_path / "wav" / "gap.wav"), np.zeros(100, dtype=np.float32), 44100)
    with pytest.raises(ValueError):
        import_labels(corpus_recordings(tmp_path), tmp_path / "other", {})


def _write_take(folder, name, labels):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.lab").write_text("".join(f"{i * 2000000} {(i + 1) * 2000000} {symbol}\n" for i, symbol in enumerate(labels)))
    seconds = np.arange(int(0.2 * len(labels) * 44100)) / 44100
    soundfile.write(str(folder / f"{name}.wav"), (0.3 * np.sin(2 * np.pi * 220 * seconds)).astype(np.float32), 44100)


def test_folders_set_style_and_language(tmp_path):
    from opensv_train.data import corpus_recordings

    corpus = tmp_path / "corpus"
    _write_take(corpus / "default", "take", ["pau", "k", "a", "pau"])
    _write_take(corpus / "Soft.en", "take", ["pau", "h", "ax", "r_", "pau"])
    _write_take(corpus / "Power" / "English", "take", ["pau", "r_", "ax", "pau"])
    _write_take(corpus / "Soft.v2", "dotted", ["pau", "s", "a", "pau"])
    import_labels(corpus_recordings(corpus), tmp_path / "data", {}, {None: {"a"}, "english": {"ax"}})
    assert (tmp_path / "data" / "wavs" / "Power" / "English" / "take.wav").exists()
    rows = (tmp_path / "data" / "transcriptions.csv").read_text().splitlines()
    assert "Soft.en/take,SP en/h en/ax en/r_ SP,0.2000000 0.2000000 0.2000000 0.2000000 0.2000000,2 2 1" in rows
    assert "default/take,SP k a SP,0.2000000 0.2000000 0.2000000 0.2000000,2 1 1" in rows

    utterances = {u.name: u for u in load_dataset(tmp_path / "data", "japanese", {"en/r_": "r"})}
    assert utterances["default/take"].style is None and {p.language for p in utterances["default/take"].phones} == {"japanese"}
    assert utterances["Soft.en/take"].style == "Soft" and [(p.language, p.symbol) for p in utterances["Soft.en/take"].phones][1:4] == [("english", "h"), ("english", "ax"), ("english", "r")]
    assert utterances["Power/English/take"].style == "Power" and {p.language for p in utterances["Power/English/take"].phones} == {"english"}
    assert utterances["Soft.v2/dotted"].style == "Soft.v2" and {p.language for p in utterances["Soft.v2/dotted"].phones} == {"japanese"}
    assert utterances["Soft.en/take"].f0_values.max() == pytest.approx(220, rel=0.02)

    table = tmp_path / "data" / "transcriptions.csv"
    original = table.read_text()
    table.write_text(original.replace("Soft.v2/dotted,", "dotted,").replace("default/take,SP k a SP", "take,SP k a SP"))
    with pytest.raises(ValueError, match="more than one take.wav"):
        load_dataset(tmp_path / "data", "japanese")
    table.write_text(original.replace("name,ph_seq,ph_dur,ph_num", "name,ph_seq,ph_dur,ph_num,style").replace(",2 2 1\n", ",2 2 1,Power\n", 1))
    with pytest.raises(ValueError, match="style column"):
        load_dataset(tmp_path / "data", "japanese")


def test_word_spans_follow_diffsinger():
    from opensv_train.data import word_spans

    assert word_spans("n i h ao SP AP".split(), {"i", "ao"}) == [1, 2, 1, 1, 1]
    assert word_spans("SP k a N t o cl AP".split(), {"a", "o", "N"}) == [2, 1, 2, 2, 1]
