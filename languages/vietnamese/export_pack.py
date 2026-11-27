from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from opensv_train.sfpk import write_sfpk
from opensv_train.voice import Voice

TABLE = 'vietnamese-xsampa-phones'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    packages = []
    for path in sorted((run / 'output/databases').glob('*/info.*.nofs')):
        metadata = json.loads(path.read_text())
        voice = Voice.load(path)
        metadata['language'] = 'vietnamese'
        metadata['phoneset'] = 'xsampa'
        metadata['support_languages'] = [table.name.split('-')[0] for table in voice.acoustic.phone_sets]
        path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')
        for role in ('duration', 'pitch', 'acoustic'):
            assert getattr(Voice.load(path), role).phone_sets[-1].name == TABLE, role
        package = run / 'sfpk' / f"{metadata['name']} {metadata['version']}.sfpk"
        stripped = write_sfpk(path, package, [], None, None, {})
        packages.append({'voice': str(path.relative_to(run)), 'sfpk': str(package.relative_to(run)), 'stripped_modes': stripped,
                         'sha256': hashlib.sha256(package.read_bytes()).hexdigest()})
        print(f"{metadata['name']}: {package} (stripped untrained modes {stripped or 'none'})")
    (run / 'sfpk' / 'packages.json').write_text(json.dumps(packages, indent=2) + '\n')


if __name__ == '__main__':
    main()
