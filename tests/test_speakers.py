import json

import torch

from opensv_train.__main__ import main
from opensv_train.nofs import InfoVoice
from opensv_train.synthetic import render_dataset
from opensv_train.voice import Voice


def test_speakers_share_models_and_keep_their_own_vectors(voice_path, tmp_path):
    base = Voice.load(voice_path)
    if base.files.info is None:
        return
    render_dataset(base, tmp_path / "same", phrases=4, seed=1, log=lambda message: None)
    teacher = Voice.load(voice_path)
    target = teacher.acoustic.speaker_vector().detach() + 0.5 * torch.randn(teacher.acoustic.speaker_vector().shape, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        teacher.acoustic.speaker.copy_(target)
    render_dataset(teacher, tmp_path / "other", phrases=4, seed=2, log=lambda message: None)

    main(["finetune", "--voice", voice_path, "--speaker", f"Same={tmp_path / 'same'}", "--speaker", f"Other={tmp_path / 'other'}",
          "--language", "japanese", "--params", "embeddings", "--anchor", "0", "--steps", "60", "--validation", "0", "--keep-level",
          "--output", str(tmp_path / "databases")])

    saved = {name: InfoVoice.load(tmp_path / "databases" / name / "info.100.nofs") for name in ("Same", "Other")}
    start = base.acoustic.speaker_vector().detach().numpy()
    moved = {name: float(((info.acoustic_speaker - start) ** 2).sum() ** 0.5) for name, info in saved.items()}
    assert moved["Other"] > 3 * moved["Same"]
    documents = [json.loads((tmp_path / "databases" / name / "info.100.nofs").read_text("utf-8")) for name in ("Same", "Other")]
    assert all(documents[0][kind] == documents[1][kind] for kind in ("acoustic", "duration", "f0", "vocoder"))
    assert [document["name"] for document in documents] == ["Same", "Other"]
    assert [document["vendor"] for document in documents] == ["", ""]
