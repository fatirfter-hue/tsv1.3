from __future__ import annotations

import json
import zipfile
from pathlib import Path

KINDS = ("acoustic", "vocoder", "duration", "f0")
UI_LANGUAGES = ("English", "日本語", "Español", "繁體中文", "Français", "한국어", "Русский", "Deutsch", "Português", "Tiếng Việt", "简体中文")


def write_sfpk(info_path: Path, output: Path, vocal_modes: list[str], profile: str | None, background: str | None, translations: dict[str, str], name: str | None = None, vendor: str | None = None) -> list[str]:
    info = json.loads(info_path.read_text("utf-8"))
    if name and name != info["name"]:
        info["name"], info["vendor"] = name, ""
    if vendor is not None:
        info["vendor"] = vendor
    names = [style["name"] for style in info["styles"] if style["name"] not in ("(base)", "(default)")]
    if missing := [name for name in vocal_modes if name not in names]:
        raise ValueError(f"{info_path} has no vocal modes {', '.join(missing)} (it has: {', '.join(names) or 'none'})")
    if unknown := set(translations) - set(UI_LANGUAGES):
        raise ValueError(f"unknown UI languages {', '.join(sorted(unknown))}; use {', '.join(UI_LANGUAGES)}")
    info["styles"] = [style for style in info["styles"] if style["name"] in ("(base)", "(default)") or style["name"] in vocal_modes]
    images = {}
    for key, given in (("profile", profile), ("background", background)):
        path = Path(given) if given else info_path.parent / f"{key}.png"
        if given or path.exists():
            images[key] = path
    models_root = info_path.parent.parent.parent / "models"
    shown = dict.fromkeys(UI_LANGUAGES, "") | {"English": info["name"]} | translations
    config = {
        "name": info["name"], "version": info["version"], "profile": "profile" in images, "background": "background" in images,
        "model_types": list(KINDS), "phonesets": [], "models": [info[kind] for kind in KINDS],
        "translations": json.dumps({language: json.dumps(name, ensure_ascii=False) if name else "" for language, name in shown.items()}, ensure_ascii=False, separators=(",", ":")),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("config.json", json.dumps(config, ensure_ascii=False, separators=(",", ":")))
        archive.writestr(zipfile.ZipInfo("models/"), "")
        for kind in KINDS:
            archive.write(models_root / kind / f"{info[kind]}.dnni", f"models/{info[kind]}.dnni")
        archive.writestr("info.nofs", json.dumps(info, ensure_ascii=False, indent=2, separators=(",", " : ")))
        for key, path in images.items():
            archive.write(path, f"{key}.png")
    return [name for name in names if name not in vocal_modes]
