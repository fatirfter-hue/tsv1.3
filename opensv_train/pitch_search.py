from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .data import Phrase
from .dnni import DnniFile
from .nofs import NofsFile, hex_vector
from .pitch import PitchModel
from .train import TrainConfig, Trainer
from .voice import Voice


@dataclass
class PitchSource:
    label: str
    model: DnniFile
    path: Path | None = None


@dataclass
class Candidate:
    source: PitchSource
    vector_label: str
    vector: np.ndarray
    scores: dict[str, float] | None = None


def _network_hash(model: DnniFile) -> str:
    # voice.nofs files carry a shared F0 network with their own speaker vector baked in; hash what the network computes, minus that vector
    pitch = PitchModel(model)
    digest = hashlib.md5(np.array([pitch.expression, pitch.expression_strength, pitch.rap_expression], np.float32).tobytes())
    for phone_set in pitch.phone_sets:
        digest.update(" ".join(phone_set.symbols).encode("utf-8"))
    for name, tensor in pitch.state_dict().items():
        if not name.startswith("speaker"):
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _names(names: list[str]) -> str:
    unique = list(dict.fromkeys(names))
    return ", ".join(unique[:3]) + (f" +{len(unique) - 3} more" if len(unique) > 3 else "")


def library_pitch(library: Path) -> tuple[list[PitchSource], list[tuple[str, np.ndarray]]]:
    users: dict[str, list[str]] = defaultdict(list)
    vectors: dict[bytes, tuple[str, np.ndarray]] = {}
    for info_path in sorted(library.glob("databases/*/info.*.nofs")):
        document = json.loads(info_path.read_text("utf-8"))
        name = document.get("name", info_path.parent.name)
        users[document["f0"]].append(name)
        vector = hex_vector(document["f0_style"])
        vectors.setdefault(vector.tobytes(), (f"{name} {document.get('version', '')}".strip(), vector))
    networks: dict[str, tuple[list[str], DnniFile, Path | None]] = {}
    for md5, names in sorted(users.items()):
        path = library / "models" / "f0" / f"{md5}.dnni"
        model = DnniFile.load(path)
        networks.setdefault(_network_hash(model), ([], model, path))[0].extend(names)
    for nofs_path in sorted(library.glob("databases/*/voice.nofs")):
        nofs = NofsFile.load(nofs_path)
        model = DnniFile.parse(nofs.read(nofs.model_keys()["pitch"]))
        name = nofs.metadata().get(".name", nofs_path.parent.name)
        vector = PitchModel(model).speaker_vector().detach().numpy().copy()
        networks.setdefault(_network_hash(model), ([], model, None))[0].append(name)
        vectors.setdefault(vector.tobytes(), (name, vector))
    return [PitchSource(_names(names), model, path) for names, model, path in networks.values()], list(vectors.values())


def _spread(phrases: list[Phrase], count: int) -> list[Phrase]:
    return phrases[::max(1, len(phrases) // count)][:count]


def _score(voice: Voice, candidates: list[Candidate], phrases: list[Phrase], device: torch.device, log) -> None:
    original = voice.pitch
    trainer = Trainer(voice, [], phrases, TrainConfig(models=("pitch",), device=str(device), rap_languages=voice.files.rap_languages), log=lambda message: None)
    by_source: dict[int, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_source[id(candidate.source)].append(candidate)
    for number, group in enumerate(by_source.values(), 1):
        model = PitchModel(group[0].source.model, group[0].vector.copy()).to(device)
        voice.pitch = model
        for candidate in group:
            with torch.no_grad():
                model.speaker.copy_(torch.from_numpy(candidate.vector))
            candidate.scores = trainer.evaluate()
        log(f"  model {number}/{len(by_source)} scored: {group[0].source.label}")
    voice.pitch = original


def search(voice: Voice, sources: list[PitchSource], vectors: list[tuple[str, np.ndarray]], phrases: list[Phrase], device: torch.device,
           screen_phrases: int = 8, keep: int = 32, final_phrases: int = 64, log=print) -> list[Candidate]:
    candidates = [Candidate(source, label, vector) for source in sources for label, vector in vectors]
    log(f"screening {len(candidates)} pairs on {len(_spread(phrases, screen_phrases))} phrases")
    _score(voice, candidates, _spread(phrases, screen_phrases), device, log)
    finalists = sorted(candidates, key=lambda candidate: candidate.scores["pitch"])[:keep]
    log(f"re-scoring the best {len(finalists)} on {len(_spread(phrases, final_phrases))} phrases")
    _score(voice, finalists, _spread(phrases, final_phrases), device, log)
    return sorted(finalists, key=lambda candidate: candidate.scores["pitch"])


def apply(voice: Voice, candidate: Candidate) -> None:
    info = voice.files.info
    if info is None:
        model = PitchModel(candidate.source.model)
        with torch.no_grad():
            model.speaker.value.copy_(torch.from_numpy(candidate.vector))
    else:
        model = PitchModel(candidate.source.model, candidate.vector.copy())
        if candidate.source.path is not None:
            info.models["pitch"] = candidate.source.path
    voice.pitch = model
    voice.files.models["pitch"] = candidate.source.model
