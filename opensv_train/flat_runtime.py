"""Owned Windows Flat instances and temporary, uniquely named test banks."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import struct
import tempfile
import time
import uuid

from .clean_workflow import atomic_json
from .common import find_language
from .windows_process import WindowsProcesses


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flat_executable(value=None):
    path = Path(value).expanduser() if value and value != 'auto' else Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Synthesizer V Studio Flat'
    if path.is_dir():
        path /= 'synthv-flat.exe'
    if not path.is_file() or not (path.parent / 'synthv-studio.mz').is_file():
        raise ValueError('Choose the Flat installation folder or synthv-flat.exe, next to synthv-studio.mz')
    return path.resolve()


def check_build(executable):
    data = (Path(executable).parent / 'synthv-studio.mz').read_bytes()
    try:
        pe = struct.unpack_from('<I', data, 60)[0]
        machine, timestamp = struct.unpack_from('<H2xI', data, pe+4)
    except struct.error as error:
        raise ValueError('Flat engine has an invalid executable header') from error
    if data[:2] != b'MZ' or data[pe:pe+4] != b'PE\0\0' or machine != 0x8664 or timestamp != 0x66e2ba12:
        raise ValueError('This Flat version is not supported for direct comparison; expected the verified Windows x64 build 66e2ba12')


def flat_library(value=None, voices=()):
    if value:
        candidates = [Path(value).expanduser()]
    else:
        candidates = []
        # Flat's portable library follows the user's redirected Documents folder.
        if os.name == 'nt':
            buffer = ctypes.create_unicode_buffer(32768)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buffer) == 0:
                candidates.append(Path(buffer.value) / 'OPSV/Dreamtonics/Synthesizer V Studio')
        candidates.extend(v.files.path.resolve().parent.parent.parent for v in voices
                          if v.files.info and (v.files.path.parent.parent.parent / 'settings/settings.xml').is_file())
    for path in candidates:
        if (path / 'databases').is_dir() and (path / 'models').is_dir():
            return path.resolve()
    raise ValueError('Flat voice library was not found. Set --flat-library to Flat\'s folder containing databases/ and models/.')


def clean_alias(directory, token):
    """Remove only this exact test bank's two recorded files; never recurse."""
    directory = Path(directory).resolve()
    if not re.fullmatch(r'TrainSVCompare_[0-9a-f]{32}_\d+', directory.name) or directory.parent.name != 'databases':
        raise ValueError('Invalid temporary Flat bank path')
    marker = directory / '.trainsv-flat.json'
    if not marker.exists():
        return
    record = json.loads(marker.read_text(encoding='utf-8'))
    if record['token'] != token:
        raise ValueError('Temporary Flat bank ownership changed')
    info = directory / record['info']
    if info.parent != directory or info.name != Path(record['info']).name:
        raise ValueError('Invalid temporary bank metadata path')
    if info.exists():
        if sha256(info) != record['sha256']:
            return  # Do not remove a file modified by somebody else.
        info.unlink()
    marker.unlink()
    try:
        directory.rmdir()
    except OSError:
        pass


def recover_aliases(library, processes):
    for marker in (Path(library) / 'databases').glob('TrainSVCompare_*/.trainsv-flat.json'):
        try:
            record = json.loads(marker.read_text(encoding='utf-8'))
            if processes.created(record['owner']) == record['owner_created']:
                continue
            if record.get('engine') and processes.created(record['engine']) == record['engine_created']:
                continue
            clean_alias(marker.parent, record['token'])
        except (OSError, ValueError, KeyError):
            continue


def copy_model(source, destination):
    expected = sha256(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.trainsv-', delete=False) as stream:
                temporary = Path(stream.name); stream.write(Path(source).read_bytes()); stream.flush(); os.fsync(stream.fileno())
            try:
                os.link(temporary, destination)  # Atomic creation; never replace an existing model.
            except FileExistsError:
                pass
        finally:
            if temporary: temporary.unlink(missing_ok=True)
    if sha256(destination) != expected:
        raise ValueError(f'Flat library contains a conflicting model file: {destination}')


def comparison_project(aliases, phonemes=None):
    tracks = []
    for index, (alias, info) in enumerate(aliases):
        group = str(uuid.uuid4())
        tracks.append(dict(dispOrder=index, dispColor='ff7db235', groups=[],
            mainGroup=dict(name='TrainSV comparison', uuid=group, parameters={},
                           notes=[dict(onset=705600000, duration=1411200000, pitch=57, lyrics='a',
                                       **({'phonemes': phonemes[index]} if phonemes else {}), attributes={})]),
            mainRef=dict(audio=dict(filename='', duration=0), database=dict(name=alias, language=info['language'],
                phoneset=info['phoneset'], backendType='SVR2', version=str(info['version'])), dictionary='', voice={},
                groupID=group, isInstrumental=False),
            mixer=dict(gainDecibel=0, pan=0, mute=False, solo=False, display=True), name=alias, renderEnabled=True))
    return dict(version=113, time=dict(meter=[dict(denominator=4, index=0, numerator=4)], tempo=[dict(position=0, bpm=120)]),
                renderConfig=dict(aspirationFormat='noAspiration', bitDepth=16, destination='./', exportMixDown=True,
                                  filename='comparison', numChannels=1, sampleRate=48000), tracks=tracks)


class OwnedFlat:
    def __init__(self, executable, library, voices, output, timeout=120, log=print):
        self.executable, self.library = Path(executable), Path(library)
        self.voices, self.output, self.timeout, self.log = voices, Path(output), timeout, log
        self.processes = WindowsProcesses()
        self.token = uuid.uuid4().hex
        self.banks, self.engine, self.engine_created, self.launcher, self.job = [], None, None, None, None

    def __enter__(self):
        try:
            recover_aliases(self.library, self.processes)
            self.output.mkdir(parents=True, exist_ok=True)
            aliases = []; phonemes = []
            for index, voice in enumerate(self.voices):
                if voice.files.info is None:
                    raise ValueError('Direct Flat comparison currently needs info.<version>.nofs voices')
                info = voice.files.info
                version = str(info.info['version'])
                if not re.fullmatch(r'[a-zA-Z0-9_.-]+', version):
                    raise ValueError('Invalid voice version for Flat comparison')
                for role, source in info.models.items():
                    kind = 'f0' if role == 'pitch' else role
                    if not re.fullmatch(r'[a-zA-Z0-9_.-]+', str(info.info[kind])):
                        raise ValueError('Invalid model reference in Flat voice metadata')
                    copy_model(source, self.library / 'models' / kind / source.name)
                alias = f'TrainSVCompare_{self.token}_{index}'
                directory = self.library / 'databases' / alias; directory.mkdir()
                filename = f'info.{version}.nofs'
                document = {**info.to_json(), 'name': alias, 'vendor': ''}
                phone_set = voice.acoustic.phone_sets[find_language(voice.acoustic.phone_sets, document['language'])]
                phonemes.append(next(symbol for symbol in phone_set.symbols if phone_set.is_vowel(symbol)))
                atomic_json(directory / filename, document)
                record = dict(token=self.token, info=filename, sha256=sha256(directory / filename), owner=os.getpid(),
                              owner_created=self.processes.created(os.getpid()))
                atomic_json(directory / '.trainsv-flat.json', record)
                self.banks.append(directory); aliases.append((alias, document))
            self.project = self.output / f'trainsv_comparison_{self.token}.svp'
            atomic_json(self.project, comparison_project(aliases, phonemes))
            self.job = self.processes.job()
            startup = subprocess.STARTUPINFO(); startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW; startup.wShowWindow = 0
            self.launcher = subprocess.Popen([str(self.executable), str(self.project)], cwd=self.executable.parent,
                                             startupinfo=startup, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.processes.assign(self.job, self.launcher.pid)
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                for process in self.processes.entries():
                    if process['ppid'] == self.launcher.pid and process['name'].lower() == 'synthv-studio.mz':
                        self.engine = process['pid']; self.engine_created = self.processes.created(self.engine)
                        self.processes.assign(self.job, self.engine)
                        for bank in self.banks:
                            marker = bank / '.trainsv-flat.json'; record = json.loads(marker.read_text(encoding='utf-8'))
                            atomic_json(marker, {**record, 'engine': self.engine, 'engine_created': self.engine_created})
                        atomic_json(self.output / 'owned_process.json', dict(engine=self.engine, engine_created=self.engine_created,
                            launcher=self.launcher.pid, project=str(self.project), token=self.token))
                        return self
                time.sleep(.25)
            raise TimeoutError('Flat did not start its comparison engine in time')
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.engine and self.processes.created(self.engine) == self.engine_created:
            self.processes.close_window(self.engine, f'Synthesizer V Studio Flat - {self.project.name}')
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline and self.processes.created(self.engine) == self.engine_created:
                time.sleep(.1)
        if self.job:
            self.processes.kernel.CloseHandle(self.job); self.job = None
        if self.launcher:
            try:
                self.launcher.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # Only our own Popen handle is used, never a process-name search.
                self.launcher.kill(); self.launcher.wait(timeout=5)
        for bank in self.banks:
            clean_alias(bank, self.token)

    def __exit__(self, *_):
        self.close()
