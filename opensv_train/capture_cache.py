"""Content-addressed, atomic storage for expensive vocoder feature captures."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def capture_context(voice, config):
    """Invalidate captures when the fixed renderer or fitting method changes."""
    root = Path(__file__).parent
    code = hashlib.sha256()
    for name in ('vocoder_analysis.py', 'capture_loss.py', 'vocoder.py', 'layers.py',
                 'native_activations.py', '_fixedpoint_cuda.py', 'harmonic_loss.py', 'common.py', 'losses.py'):
        code.update(name.encode())
        code.update((root / name).read_bytes())
    return dict(format=1, vocoder=hashlib.sha256(voice.files.models['vocoder'].serialize()).hexdigest(),
                code=code.hexdigest(), iterations=config.capture_iterations, lr=config.capture_learning_rate)


class CaptureCache:
    def __init__(self, directory, context):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.context = context

    def key(self, phrase_key, audio, f0, voiced, initial_frames):
        digest = hashlib.sha256(json.dumps(
            dict(context=self.context, phrase=phrase_key), sort_keys=True).encode())
        for value in (audio, f0, voiced, initial_frames):
            array = np.ascontiguousarray(value)
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        return digest.hexdigest()

    def load(self, key, frames):
        path = self.directory / f'{key}.npz'
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as archive:
            values = archive['frames'].copy()
            metadata = json.loads(str(archive['metadata']))
        if values.shape != (frames, 72) or not np.isfinite(values).all():
            raise ValueError(f'Invalid capture cache: {path}')
        if metadata['key'] != key or metadata['context'] != self.context:
            raise ValueError(f'Capture cache context mismatch: {path}')
        return values, metadata

    def save(self, key, frames, metrics):
        values = np.asarray(frames, np.float32)
        if values.ndim != 2 or values.shape[1] != 72 or not np.isfinite(values).all():
            raise ValueError('Cannot cache invalid vocoder frames')
        metadata = dict(key=key, context=self.context, metrics=metrics)
        path = self.directory / f'{key}.npz'
        temporary = path.with_suffix('.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, frames=values, metadata=json.dumps(metadata, sort_keys=True))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        return metadata
