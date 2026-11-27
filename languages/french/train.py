from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def vocal_modes(dataset: Path) -> list[str]:
    return sorted(path.name for path in (dataset / 'wavs').iterdir() if path.is_dir() and path.name != 'default')


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--voice', type=Path, required=True, help='initialized voice with the French phone set')
    parser.add_argument('--data', type=Path, required=True, help='folder of per-speaker datasets made by prepare.py')
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--only', help='comma-separated speaker subset')
    args = parser.parse_args()
    voice = args.voice
    sidecar = json.loads(Path(f'{voice}.language.json').read_text())
    args.runs.mkdir(parents=True, exist_ok=True)
    for dataset in sorted(path for path in args.data.iterdir() if path.is_dir()):
        speaker, modes = dataset.name, vocal_modes(dataset)
        if args.only and speaker not in args.only.split(','):
            continue
        run = args.runs / speaker
        if (run / 'complete.json').exists():
            print(f'{speaker}: already complete, skipping')
            continue
        command = [sys.executable, '-m', 'opensv_train', 'finetune',
                   '--voice', str(voice), '--data', str(dataset), '--language', 'french',
                   '--models', 'acoustic,duration,pitch', '--steps', str(args.steps),
                   '--batch', '1', '--anchor', '1', '--warmup', '100',
                   '--lr', '1.5e-4', '--lr-end', '1.5e-5',
                   '--evaluate-every', '250', '--log-every', '25', '--seed', '0',
                   '--validation', '0.1',
                   '--name', speaker, '--version', '301',
                   '--run', str(run), '--output', str(run / 'output' / 'databases' / speaker),
                   '--history', str(run / 'history.json'), '--device', 'cuda']
        if modes:
            command += ['--vocal-modes', ','.join(modes)]
        run.mkdir(parents=True, exist_ok=True)
        (run / 'initialization.json').write_text(json.dumps({
            'speaker': speaker, 'dataset': str(dataset), 'vocal_modes': modes,
            'steps': args.steps, 'specification_sha256': sidecar['specification_sha256'],
            'stock_sha256': sidecar['stock_model_sha256'],
            'expanded_parameter_sha256': {role: details['expanded_parameter_sha256'] for role, details in sidecar['models'].items()},
            'stock_sha256_voice': sha256(voice),
            'command': command,
        }, indent=2) + '\n')
        started = time.time()
        print(f'{speaker}: starting ({time.strftime("%H:%M:%S")})', flush=True)
        with (run / 'train.log').open('w') as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        if code != 0:
            print(f'{speaker}: FAILED with code {code}', flush=True)
            sys.exit(code)
        history = json.loads((run / 'history.json').read_text())
        scored = [row for row in history if 'mel' in row]
        selected = min(scored, key=lambda row: row['mel'])
        document = json.loads((run / 'initialization.json').read_text())
        document.update(completed=time.strftime('%Y-%m-%dT%H:%M:%S'), seconds=time.time() - started,
                        selected_step=selected['step'], selected_metrics={k: selected[k] for k in ('mel', 'voicing')})
        (run / 'complete.json').write_text(json.dumps(document, indent=2) + '\n')
        (run / 'state.pt').unlink(missing_ok=True)
        print(f'{speaker}: done in {(time.time() - started) / 60:.1f} min, best step {selected["step"]} '
              f'(mel {selected["mel"]:.4f}), first {history[0].get("mel")}', flush=True)
    print('ALL_RUNS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
