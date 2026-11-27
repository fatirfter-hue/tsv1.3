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
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=2000)
    args = parser.parse_args()
    run, voice = args.run, args.voice
    datasets = sorted(path for path in args.data.iterdir() if path.is_dir())
    speakers = {dataset.name: vocal_modes(dataset) for dataset in datasets}
    sidecar = json.loads(Path(f'{voice}.language.json').read_text())
    command = [sys.executable, '-m', 'opensv_train', 'finetune',
               '--voice', str(voice), '--language', 'french',
               '--models', 'acoustic,duration,pitch', '--steps', str(args.steps),
               '--batch', '1', '--anchor', '1', '--warmup', '100',
               '--lr', '1.5e-4', '--lr-end', '1.5e-5',
               '--evaluate-every', '250', '--log-every', '25', '--seed', '0',
               '--validation', '0.1', '--speaker-balance', '0.5',
               '--version', '301',
               '--run', str(run), '--output', str(run / 'output' / 'databases'),
               '--history', str(run / 'history.json'), '--device', 'cuda']
    for dataset in datasets:
        command += ['--speaker', f'{dataset.name}={dataset}']
    run.mkdir(parents=True, exist_ok=True)
    (run / 'initialization.json').write_text(json.dumps({
        'speakers': speakers, 'steps': args.steps,
        'dataset': {dataset.name: str(dataset) for dataset in datasets},
        'specification_sha256': sidecar['specification_sha256'],
        'stock_sha256': sidecar['stock_model_sha256'],
        'expanded_parameter_sha256': {role: details['expanded_parameter_sha256'] for role, details in sidecar['models'].items()},
        'stock_sha256_voice': sha256(voice), 'command': command,
    }, indent=2) + '\n')
    started = time.time()
    print(f'starting multispeaker run at {time.strftime("%H:%M:%S")}', flush=True)
    with (run / 'train.log').open('w') as log:
        code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    if code != 0:
        print(f'FAILED with code {code}', flush=True)
        sys.exit(code)
    history = json.loads((run / 'history.json').read_text())
    scored = [row for row in history if 'mel' in row]
    selected = min(scored, key=lambda row: row['mel'])
    document = json.loads((run / 'initialization.json').read_text())
    document.update(completed=time.strftime('%Y-%m-%dT%H:%M:%S'), seconds=time.time() - started,
                    selected_step=selected['step'], selected_metrics={k: selected[k] for k in ('mel', 'voicing')})
    (run / 'complete.json').write_text(json.dumps(document, indent=2) + '\n')
    (run / 'state.pt').unlink(missing_ok=True)
    print(f'done in {(time.time() - started) / 60:.1f} min, best step {selected["step"]} (mel {selected["mel"]:.4f})', flush=True)
    print('MULTISPEAKER_TRAINING_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
