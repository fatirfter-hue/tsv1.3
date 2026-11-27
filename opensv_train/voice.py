from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from .dnni import DnniFile
from .nofs import InfoVoice, NofsFile, is_info_voice

ROLES = ("duration", "pitch", "acoustic", "vocoder")
INFO_KINDS = {"duration": "duration", "pitch": "f0", "acoustic": "acoustic", "vocoder": "vocoder"}


@dataclass
class VoiceFiles:
    path: Path
    models: dict[str, DnniFile]
    metadata: dict[str, str]
    nofs: NofsFile | None = None
    info: InfoVoice | None = None

    @property
    def vocal_modes(self) -> list[str]:
        if self.info is not None:
            return list(self.info.vocal_modes)
        return self.metadata.get(".timbre_styles", "").split()

    @property
    def rap_languages(self) -> list[str]:
        return self.metadata.get(".feature_rap_languages", "").split()


def load_voice(path) -> VoiceFiles:
    path = Path(path).expanduser()
    if is_info_voice(path):
        info = InfoVoice.load(path)
        models = {role: DnniFile.load(info.models[role]) for role in ROLES}
        metadata = {".name": info.info.get("name", ""), ".language": info.info.get("language", "")}
        return VoiceFiles(path, models, metadata, info=info)
    nofs = NofsFile.load(path)
    keys = nofs.model_keys()
    models = {role: DnniFile.parse(nofs.read(keys[role])) for role in ROLES}
    return VoiceFiles(path, models, nofs.metadata(), nofs=nofs)


def model_hash(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def write_nofs_voice(voice: VoiceFiles, output: Path, name: str | None = None) -> Path:
    keys = voice.nofs.model_keys()
    replacements = {keys[role]: voice.models[role].serialize() for role in ROLES}
    if name is not None:
        replacements[b".name"] = name.encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(voice.nofs.replace(replacements))
    return output


def write_info_voice(voice: VoiceFiles, database_directory: Path, version: str, name: str | None = None, vendor: str | None = None) -> Path:
    info = voice.info
    models_root = database_directory.parent.parent / "models"
    document = info.to_json()
    for role in ROLES:
        data = voice.models[role].serialize()
        original = info.models[role]
        reference = original.stem if data == original.read_bytes() else model_hash(data)
        target = models_root / INFO_KINDS[role] / f"{reference}.dnni"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        document[INFO_KINDS[role]] = reference
    if name is not None and name != document.get("name"):
        document["name"] = name
        document["vendor"] = ""
    if vendor is not None:
        document["vendor"] = vendor
    document["version"] = version
    database_directory.mkdir(parents=True, exist_ok=True)
    output = database_directory / f"info.{version}.nofs"
    output.write_text(json.dumps(document, ensure_ascii=False, indent=2, separators=(",", " : ")), "utf-8")
    return output


class Speaker(torch.nn.Module):

    def __init__(self, name: str, files: VoiceFiles, duration_voice, pitch_speaker, acoustic_speaker, default_style, vocal_modes: dict[str, torch.Tensor]):
        super().__init__()
        self.name = name
        self.files = files

        def parameter(value):
            return torch.nn.Parameter(value.detach().clone())

        self.duration_voice = parameter(duration_voice)
        self.pitch_speaker = parameter(pitch_speaker)
        self.acoustic_speaker = parameter(acoustic_speaker)
        self.default_style = parameter(default_style)
        self.vocal_modes = list(vocal_modes)
        self.mode_styles = torch.nn.ParameterList(parameter(value) for value in vocal_modes.values())


class Voice(torch.nn.Module):

    def __init__(self, files: VoiceFiles):
        super().__init__()
        from .acoustic import AcousticModel
        from .duration import DurationModel
        from .pitch import PitchModel
        from .vocoder import Vocoder

        self.files = files
        info = files.info
        if info is None:
            self.duration = DurationModel(files.models["duration"])
            self.pitch = PitchModel(files.models["pitch"])
            self.acoustic = AcousticModel(files.models["acoustic"], files.vocal_modes)
        else:
            self.duration = DurationModel(files.models["duration"], info.duration_voice)
            self.pitch = PitchModel(files.models["pitch"], info.pitch_speaker)
            self.acoustic = AcousticModel(files.models["acoustic"], list(info.vocal_modes), info.acoustic_speaker, info.default_style, list(info.vocal_modes.values()))
        self.vocoder = Vocoder(files.models["vocoder"])
        self.speakers = torch.nn.ModuleDict()
        self.speaker = None

    @classmethod
    def load(cls, path) -> "Voice":
        return cls(load_voice(path))

    @property
    def models(self) -> dict[str, torch.nn.Module]:
        return {"duration": self.duration, "pitch": self.pitch, "acoustic": self.acoustic, "vocoder": self.vocoder}

    def export(self) -> VoiceFiles:
        from .layers import export_parameters

        for model in self.models.values():
            export_parameters(model)
        info = self.files.info
        if info is not None:
            info.duration_voice = self.duration.voice.detach().cpu().numpy()
            info.pitch_speaker = self.pitch.speaker.detach().cpu().numpy()
            info.acoustic_speaker = self.acoustic.speaker.detach().cpu().numpy()
            info.default_style = self.acoustic.default_style.detach().cpu().numpy()
            info.vocal_modes = {name: style.detach().cpu().numpy() for name, style in zip(self.acoustic.vocal_modes, self.acoustic.mode_styles)}
        return self.files

    def add_speaker(self, name: str, start, vocal_modes: list[str], language: str) -> Speaker:
        base = self.files.info
        if base is None:
            raise ValueError("several speakers need an info.<version>.nofs voice to start from")
        start_info = base if start is None else InfoVoice.load(start)
        shared = {role: start_info.models[role].stem == base.models[role].stem for role in ROLES}
        current = {"duration": self.duration.voice, "pitch": self.pitch.speaker, "acoustic": self.acoustic.speaker, "style": self.acoustic.default_style}
        own = {"duration": torch.from_numpy(start_info.duration_voice), "pitch": torch.from_numpy(start_info.pitch_speaker),
               "acoustic": torch.from_numpy(start_info.acoustic_speaker), "style": torch.from_numpy(start_info.default_style)}
        values = {key: own[key] if shared["acoustic" if key == "style" else key] else current[key] for key in current}
        default = values["style"]
        modes = {mode: torch.from_numpy(start_info.vocal_modes[mode]) if shared["acoustic"] and mode in start_info.vocal_modes else default for mode in vocal_modes}
        info = dataclasses.replace(start_info, info={**start_info.info, "language": language}, models=dict(base.models), vocal_modes={}, mode_extras={})
        files = VoiceFiles(self.files.path, self.files.models, {".name": name, ".language": info.info.get("language", "")}, info=info)
        speaker = Speaker(name, files, values["duration"], values["pitch"], values["acoustic"], values["style"], modes).to(self.acoustic.speaker.device)
        self.speakers[name] = speaker
        borrowed = [role for role in ROLES if role != "vocoder" and not shared[role]]
        if start is not None and borrowed:
            print(f"{name}: {start} uses other {', '.join(borrowed)} models; those vectors start from the base voice")
        return speaker

    def use(self, name: str | None) -> None:
        if name is None or name == self.speaker:
            return
        speaker = self.speakers[name]
        self.duration.voice = speaker.duration_voice
        self.pitch.speaker = speaker.pitch_speaker
        self.acoustic.speaker = speaker.acoustic_speaker
        self.acoustic.default_style = speaker.default_style
        self.acoustic.mode_styles = speaker.mode_styles
        self.acoustic.vocal_modes = speaker.vocal_modes
        self.files = speaker.files
        self.speaker = name

    def set_vocal_modes(self, names: list[str]) -> None:
        acoustic = self.acoustic
        if names == acoustic.vocal_modes:
            return
        if self.files.info is None:
            raise ValueError("vocal modes can only be added to or removed from info voices")
        current = dict(zip(acoustic.vocal_modes, acoustic.mode_styles))
        acoustic.mode_styles = torch.nn.ParameterList(
            current[name] if name in current else torch.nn.Parameter(acoustic.default_style.detach().clone()) for name in names
        )
        acoustic.vocal_modes = list(names)

    def save(self, output, name: str | None = None, version: str | None = None, vendor: str | None = None) -> Path:
        if vendor is not None and self.files.info is None:
            raise ValueError('--vendor needs an info.<version>.nofs starting voice')
        files = self.export()
        output = Path(output).expanduser()
        if files.info is None:
            return write_nofs_voice(files, output, name)
        return write_info_voice(files, output, version or files.info.info.get("version", "100"), name, vendor)
