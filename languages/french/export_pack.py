from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from opensv_train.common import read_phone_set
from opensv_train.dnni import DnniFile
from opensv_train.languages import _write_phone_set, parameter_hash
from opensv_train.sfpk import write_sfpk
from opensv_train.voice import Voice

LAYOUTS = {'duration': (0,), 'f0': (0, 0), 'acoustic': (0, 0)}
OLD_TABLE = 'french-millefeuille-phones'
NEW_TABLE = 'french-xsampa-phones'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True, help='multi-speaker run folder made by train_multispeaker.py')
    args = parser.parse_args()
    run = args.run.resolve()
    keep_modes = json.loads((run / 'initialization.json').read_text())['speakers']
    source, output = run / 'output', run / 'output_svf'
    mapping, models = {}, []
    for path in sorted((source / 'models').glob('*/*.dnni')):
        kind = path.parent.name
        model = DnniFile.load(path)
        if kind in LAYOUTS:
            frontend = model.root.child(*LAYOUTS[kind])
            for node in frontend.children[0].children:
                table = read_phone_set(node)
                if table.name == OLD_TABLE:
                    table.name = NEW_TABLE
                    _write_phone_set(node, table)
        data = model.serialize()
        reference = hashlib.md5(data).hexdigest() if data != path.read_bytes() else path.stem
        target = output / 'models' / kind / (reference + '.dnni')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        mapping[(kind, path.stem)] = reference
        models.append({'source': str(path.relative_to(run)), 'export': str(target.relative_to(run)),
                       'sha256': hashlib.sha256(data).hexdigest()})
    voices, packages = [], []
    for path in sorted((source / 'databases').glob('*/info.*.nofs')):
        metadata = json.loads(path.read_text())
        original = Voice.load(path)
        metadata['phoneset'] = 'xsampa'
        metadata['support_languages'] = [p.name.split('-')[0] for p in original.acoustic.phone_sets]
        for kind in ('duration', 'f0', 'acoustic', 'vocoder'):
            metadata[kind] = mapping[(kind, metadata[kind])]
        target = output / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')
        exported = Voice.load(target)
        for role in ('duration', 'pitch', 'acoustic', 'vocoder'):
            assert parameter_hash(getattr(original, role)) == parameter_hash(getattr(exported, role)), role
        for role in ('duration', 'pitch', 'acoustic'):
            assert getattr(exported, role).phone_sets[-1].name == NEW_TABLE
        voices.append(str(target.relative_to(run)))
        name = metadata['name']
        package = output / 'sfpk' / f'{name}.sfpk'
        stripped = write_sfpk(target, package, keep_modes.get(name, []), None, None, {})
        packages.append({'voice': str(target.relative_to(run)), 'sfpk': str(package.relative_to(run)),
                         'kept_modes': keep_modes.get(name, []), 'stripped_modes': stripped,
                         'sha256': hashlib.sha256(package.read_bytes()).hexdigest()})
        print(f"{name}: {package.name} (kept {keep_modes.get(name, []) or 'no modes'}, stripped {stripped or 'none'})")
    (output / 'compatibility.json').write_text(json.dumps({
        'source': str(source.relative_to(run)), 'phoneset': 'xsampa', 'model_phone_set': NEW_TABLE,
        'voices': voices, 'models': models, 'packages': packages,
        'verification': 'All exported voices reload; all learned parameter hashes match source; sfpk written per voice.'
    }, indent=2) + '\n')
    print(f'exported {len(voices)} compatible voices and {len(packages)} .sfpk packages: {output}')


if __name__ == '__main__':
    main()
