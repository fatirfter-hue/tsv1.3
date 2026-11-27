from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from .common import PhoneSet, find_language, read_phone_set
from .dnni import MATRIX_TYPES, convert_to_dense_float, read_matrix, read_vector
from .voice import Voice, VoiceFiles


def parameter_hash(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        array = parameter.detach().cpu().contiguous().numpy()
        for value in (name, str(array.dtype)):
            digest.update(value.encode() + b"\0")
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _write_phone_set(node, phone_set: PhoneSet) -> None:
    def string(value):
        data = value.encode("utf-8")
        return struct.pack("<I", len(data)) + data

    def strings(values):
        return struct.pack("<I", len(values)) + b"".join(string(value) for value in values)

    node.payload = string(phone_set.name) + b"".join(strings(values) for values in (
        phone_set.symbols, phone_set.categories, phone_set.unified, phone_set.classes))


def _resize_vector(node, values) -> None:
    values = np.asarray(values, dtype="<f4")
    if node.type != "prim1" or values.ndim != 1:
        raise ValueError("expected a vector primitive")
    node.payload = struct.pack("<I", len(values)) + values.tobytes()


def expand_language(files: VoiceFiles, specification: dict) -> tuple[VoiceFiles, dict]:
    name = specification["name"]
    prefix = specification["unified_prefix"]
    entries = specification["phonemes"]
    if not isinstance(name, str) or not name or not isinstance(prefix, str) or not prefix:
        raise ValueError("language name and unified_prefix must be nonempty strings")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("phonemes must be a nonempty object")
    if any(not isinstance(symbol, str) or not symbol or any(c.isspace() for c in symbol) or "/" in symbol for symbol in entries):
        raise ValueError("phoneme symbols must be nonempty tokens without '/' or whitespace")
    source = Voice(copy.deepcopy(files))
    expanded = copy.deepcopy(files)
    nodes = expanded.models
    layouts = {
        "duration": (nodes["duration"].root.child(0), nodes["duration"].root.child(2, 0)),
        "pitch": (nodes["pitch"].root.child(0, 0), nodes["pitch"].root.child(0, 3, 1, 0)),
        "acoustic": (nodes["acoustic"].root.child(0, 0), nodes["acoustic"].root.child(0, 2, 3, 0)),
    }
    report = {"language": name, "parameter_hash_format": "SHA256 sorted(name NUL dtype NUL shape tensor-bytes); shape has no trailing NUL", "stock_model_sha256": {
        role: hashlib.sha256(model.serialize()).hexdigest() for role, model in files.models.items()}, "specification_sha256": hashlib.sha256(
        json.dumps(specification, sort_keys=True, ensure_ascii=False).encode()).hexdigest(), "models": {}}
    for role, (frontend, language_node) in layouts.items():
        model = source.models[role]
        if any(name in table.name or table.name in name for table in model.phone_sets):
            raise ValueError(f"language {name!r} overlaps an existing {role} phone set")
        unified = read_phone_set(frontend.children[1])
        previous_count = len(unified.symbols)
        symbols, categories, targets, seed_indices = [], [], [], []
        for symbol, entry in entries.items():
            if "alias_of" in entry:
                if entry["alias_of"] not in symbols:
                    raise ValueError(f"alias {symbol} must refer to an earlier phoneme")
                previous = symbols.index(entry["alias_of"])
                symbols.append(symbol)
                categories.append(categories[previous])
                targets.append(targets[previous])
                continue
            table = model.phone_sets[find_language(model.phone_sets, entry["source_language"])]
            index = table.symbols.index(entry["source_symbol"])
            category = entry.get("category", table.categories[index])
            if category not in unified.classes:
                raise ValueError(f"unsupported category {category!r} for {symbol}")
            seed = unified.symbols.index(table.unified[index])
            target = table.unified[index] if entry.get("share", False) else prefix + symbol
            if not entry.get("share", False):
                if target in unified.symbols:
                    raise ValueError(f"unified phoneme already exists: {target}")
                unified.symbols.append(target)
                unified.categories.append(category)
                unified.unified.insert(len(unified.symbols) - 1, target)
                seed_indices.append(seed)
            elif category != unified.categories[seed]:
                raise ValueError(f"shared phone {symbol} must keep its unified category")
            symbols.append(symbol)
            categories.append(category)
            targets.append(target)
        _write_phone_set(frontend.children[1], unified)
        table_node = copy.deepcopy(frontend.children[0].children[0])
        _write_phone_set(table_node, PhoneSet(name, symbols, categories, targets, list(unified.classes)))
        frontend.children[0].children.append(table_node)
        languages = read_matrix(language_node)
        language_index = find_language(model.phone_sets, specification["language_initialization"])
        if languages.shape[1] != len(model.phone_sets):
            raise ValueError(f"{role} language embedding width disagrees with its tables")
        convert_to_dense_float(language_node, np.concatenate([languages, languages[:, language_index:language_index + 1]], axis=1))
        if role == "duration":
            phone_node = nodes[role].root.child(3, 0)
            phones = read_matrix(phone_node)
            if phones.shape[1] != previous_count:
                raise ValueError("duration phone embedding width disagrees with its table")
            convert_to_dense_float(phone_node, np.concatenate([phones, phones[:, seed_indices]], axis=1))
        elif role == "acoustic":
            normalizer = frontend.children[3]
            lower, upper, target = [read_vector(child) for child in normalizer.children]
            if len(lower) != previous_count + 1 or not np.array_equal(target, [0, 1]):
                raise ValueError("language expansion requires a [0, 1] acoustic phone normalizer")
            if any(lower[index] != 0 or upper[index] != 1 for index in seed_indices):
                raise ValueError("initialization phones must have [0, 1] input bounds")
            _resize_vector(normalizer.children[0], np.concatenate([lower[:-1], np.zeros(len(seed_indices)), lower[-1:]]))
            _resize_vector(normalizer.children[1], np.concatenate([upper[:-1], np.ones(len(seed_indices)), upper[-1:]]))
            struct.pack_into("<I", payload := bytearray(frontend.payload), 0, len(unified.symbols) + 1)
            frontend.payload = bytes(payload)
            encoder = source.acoustic.phoneme_encoder.layers[0]
            if not hasattr(encoder, "taps"):
                raise ValueError("language expansion requires a convolutional acoustic phone encoder")
            convolution = nodes[role].root.child(0, 2, 0, 0)
            taps = [child for child in convolution.children if child.type in MATRIX_TYPES]
            if convolution.type != "modl1" or len(taps) != len(encoder.taps):
                raise ValueError("unexpected acoustic encoder serialization")
            for target_node in taps:
                weights = read_matrix(target_node)
                if weights.shape[1] != previous_count + 1:
                    raise ValueError("unexpected acoustic encoder input width")
                convert_to_dense_float(target_node, np.concatenate([weights[:, :-1], weights[:, seed_indices], weights[:, -1:]], axis=1))
        report["models"][role] = {"stock_parameter_sha256": parameter_hash(model), "added_unified_phones": len(seed_indices)}
    result = Voice(copy.deepcopy(expanded))
    report["models"]["vocoder"] = {"stock_parameter_sha256": parameter_hash(source.vocoder), "added_unified_phones": 0}
    for role, details in report["models"].items():
        details["expanded_parameter_sha256"] = parameter_hash(result.models[role])
    return expanded, report


def load_specification(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
