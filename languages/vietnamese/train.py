from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--voice', type=Path, required=True, help='initialized voice with the Vietnamese phone set')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--gain', help='fixed recording gain, for corpora recorded far from the voice\'s level')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--final-version')
    args = parser.parse_args()
    run, voice, dataset = args.run, args.voice, args.dataset
    sidecar = json.loads(Path(f'{voice}.language.json').read_text())
    command = [sys.executable, '-m', 'opensv_train', 'finetune',
               '--voice', str(voice), '--data', str(dataset), '--language', 'vietnamese',
               '--models', 'acoustic,duration,pitch', '--steps', str(args.steps),
               '--batch', '1', '--anchor', '1', '--consonant-weight', '4', '--warmup', '100',
               '--lr', '1.5e-4', '--lr-end', '1.5e-5',
               '--evaluate-every', '250', '--log-every', '25', '--seed', '0',
               '--validation', '0.1', '--name', args.name, '--version', '301',
               '--run', str(run), '--output', str(run / 'output' / 'databases' / args.name),
               '--history', str(run / 'history.json'), '--device', 'cuda'] + (['--gain', args.gain] if args.gain else []) + (['--resume'] if args.resume else []) + (['--final-version', args.final_version] if args.final_version else [])
    run.mkdir(parents=True, exist_ok=True)
    (run / 'initialization.json').write_text(json.dumps({
        'dataset': str(dataset), 'steps': args.steps,
        'specification_sha256': sidecar['specification_sha256'],
        'stock_sha256': sidecar['stock_model_sha256'],
        'expanded_parameter_sha256': {role: details['expanded_parameter_sha256'] for role, details in sidecar['models'].items()},
        'initial_voice_sha256': sha256(voice), 'command': command,
    }, indent=2) + '\n')
    started = time.time()
    print(f'starting at {time.strftime("%H:%M:%S")}', flush=True)
    with (run / 'train.log').open('a' if args.resume else 'w') as log:
        code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    if code != 0:
        sys.exit(f'FAILED with code {code}')
    history = json.loads((run / 'history.json').read_text())
    scored = [row for row in history if 'mel' in row]
    selected = min(scored, key=lambda row: row['mel'])
    document = json.loads((run / 'initialization.json').read_text())
    document.update(completed=time.strftime('%Y-%m-%dT%H:%M:%S'), seconds=time.time() - started,
                    selected_step=selected['step'], first=history[0], selected=selected)
    (run / 'complete.json').write_text(json.dumps(document, indent=2) + '\n')
    (run / 'state.pt').unlink(missing_ok=True)
    print(f'done in {(time.time() - started) / 60:.1f} min, best acoustic step {selected["step"]} (mel {selected["mel"]:.4f}, first {history[0].get("mel")})', flush=True)


if __name__ == '__main__':
    main()
