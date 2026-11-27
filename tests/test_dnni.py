import json
import struct
from pathlib import Path

import numpy as np
import pytest

from opensv_train.dnni import DnniFile, read_vector, write_vector
from opensv_train.nofs import NofsFile, decode_config_name
from opensv_train.voice import INFO_KINDS, load_voice, write_info_voice, write_nofs_voice


FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "dnni_v3.json").read_text())


@pytest.mark.parametrize("fixture", FIXTURES["valid"], ids=lambda fixture: fixture["name"])
@pytest.mark.parametrize("encoding", ["plaintext", "encrypted"])
def test_read_and_export_model(fixture, encoding, tmp_path):
    data = bytes.fromhex(fixture[encoding])
    path = tmp_path / "model.dnni"
    path.write_bytes(data)
    model = DnniFile.load(path)

    assert model.version == fixture["version"]
    assert model.root.type == "cmpu0"
    assert len(model.root.children) == 1
    np.testing.assert_array_equal(read_vector(model.root.child(0)), [-1.25, 2.5, 0.0])
    assert model.serialize() == bytes.fromhex(fixture["plaintext"])
    assert path.read_bytes() == data


@pytest.mark.parametrize("fixture", FIXTURES["valid"], ids=lambda fixture: fixture["name"])
def test_decrypted_model_exports_modified_weights(fixture):
    model = DnniFile.parse(bytes.fromhex(fixture["encrypted"]))
    write_vector(model.root.child(0), np.array([3.5, -7.0, 0.25]))
    exported = model.serialize()
    reloaded = DnniFile.parse(exported)

    assert struct.unpack_from("<II", exported) == (0x7FCA00FF, fixture["version"])
    np.testing.assert_array_equal(read_vector(reloaded.root.child(0)), [3.5, -7.0, 0.25])
    assert reloaded.root.payload == model.root.payload


@pytest.mark.parametrize("fixture", FIXTURES["invalid"], ids=lambda fixture: fixture["name"])
def test_reject_invalid_v3_model(fixture):
    with pytest.raises(ValueError):
        DnniFile.parse(bytes.fromhex(fixture["encrypted"]))


@pytest.mark.parametrize("data", [b"", b"\xff" * 7, struct.pack("<II", 0, 3), struct.pack("<II", 0x7FCA00FF, 4)])
def test_reject_invalid_outer_header(data):
    with pytest.raises(ValueError):
        DnniFile.parse(data)


@pytest.mark.parametrize("fixture", FIXTURES["valid"], ids=lambda fixture: fixture["name"])
def test_info_voice_loads_v3_models_and_exports_readable_references(fixture, tmp_path):
    data = bytes.fromhex(fixture["encrypted"])
    database = tmp_path / "databases" / "Original"
    database.mkdir(parents=True)
    document = {
        "name": "Original", "version": "100", "duration_style": "00000000", "f0_style": "00000000",
        "styles": [{"name": name, "data": "00000000"} for name in ("(base)", "(default)")],
    }
    for kind in INFO_KINDS.values():
        directory = tmp_path / "models" / kind
        directory.mkdir(parents=True)
        (directory / "original.dnni").write_bytes(data)
        document[kind] = "original"
    source = database / "info.100.nofs"
    source.write_text(json.dumps(document))

    voice = load_voice(source)
    output = write_info_voice(voice, tmp_path / "databases" / "Exported", "101")
    exported = load_voice(output)

    for role, kind in INFO_KINDS.items():
        assert exported.info.info[kind] != "original"
        assert exported.info.models[role].read_bytes() == bytes.fromhex(fixture["plaintext"])
        assert voice.info.models[role].read_bytes() == data
        np.testing.assert_array_equal(read_vector(exported.models[role].root.child(0)), [-1.25, 2.5, 0.0])


@pytest.mark.parametrize("fixture", FIXTURES["valid"], ids=lambda fixture: fixture["name"])
def test_embedded_v3_models_export_with_resized_nofs_index(fixture, tmp_path):
    fields = {
        "model_duration": b"duration", "model_timbre_pred": b"acoustic", "model_vocoder": b"vocoder",
        "model_duration_arch": b"gen2a", "model_timbre_arch": b"dds", "model_vocoder_arch": b"nhv",
    }
    configuration = struct.pack("<II", 0xFEFF, len(fields))
    for ordinal, (name, value) in enumerate(fields.items()):
        key = decode_config_name(name.encode())
        configuration += struct.pack("<IIH", 0, ordinal, len(key)) + key
        configuration += struct.pack("<IH", 1, len(value)) + value
    encrypted = bytes.fromhex(fixture["encrypted"])
    entries = [(b"\x91", configuration), (b".name", b"Original")]
    entries += [(key, encrypted) for key in (b"duration", b"acoustic", b"vocoder", b"f0model-dds")]
    index_size = 10 + 12 * len(entries)
    index = struct.pack("<IH", index_size, 0x1000)
    records = b""
    for key, value in entries:
        index += struct.pack("<IQ", 0, 16 + index_size + len(records))
        size = 16 + len(key) + len(value)
        records += struct.pack("<IHH", size, 1, len(key)) + key
        records += struct.pack("<I", len(value)) + value + struct.pack("<I", size)
    index += struct.pack("<I", index_size)
    source = tmp_path / "voice.nofs"
    original = struct.pack("<IIQ", 0xF580, 10, 16 + len(index) + len(records)) + index + records
    source.write_bytes(original)

    output = write_nofs_voice(load_voice(source), tmp_path / "exported.nofs")
    exported = NofsFile.load(output)
    reloaded = load_voice(output)

    assert source.read_bytes() == original
    assert output.stat().st_size < source.stat().st_size
    assert exported.index_offsets() == exported.record_offsets()
    assert exported.metadata()[".name"] == "Original"
    for role, key in exported.model_keys().items():
        assert exported.read(key) == bytes.fromhex(fixture["plaintext"])
        np.testing.assert_array_equal(read_vector(reloaded.models[role].root.child(0)), [-1.25, 2.5, 0.0])
