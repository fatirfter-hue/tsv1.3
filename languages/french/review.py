from __future__ import annotations

import argparse
import json
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from opensv_train.data import load_dataset

def hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True, help='folder of per-speaker datasets made by prepare.py')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    DATA, OUT = args.data, args.out
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    problems = []
    for dataset in sorted(path for path in DATA.iterdir() if path.is_dir()):
        speaker = dataset.name
        (OUT / speaker).mkdir(exist_ok=True)
        utterances = load_dataset(dataset, 'french', f0_method='rmvpe')
        for utterance in utterances:
            if not utterance.notes:
                problems.append(f'{speaker}/{utterance.name}: no notes')
                continue
            times, values = utterance.f0_times, utterance.f0_values
            voiced = values > 0
            total = int(voiced.sum())
            outside = 0
            rest_voiced = 0
            note_voiced = 0
            deviations = []
            for note in utterance.notes:
                inside = (times >= note.start) & (times < note.end)
                count = int(voiced[inside].sum())
                note_voiced += count
                if note.rest:
                    rest_voiced += count
                elif count:
                    median = float(np.median(values[inside & voiced]))
                    deviations.append(1200 * np.log2(median / 440.0) - 100 * (note.pitch - 69))
            outside = total - note_voiced
            deviations = np.array(deviations)
            rows.append({'speaker': speaker, 'recording': utterance.name, 'notes': len(utterance.notes),
                         'words': len({note.word for note in utterance.notes}),
                         'rests': sum(1 for note in utterance.notes if note.rest),
                         'voiced_frames': total, 'voiced_outside_notes': int(outside),
                         'note_voiced': note_voiced, 'rest_voiced': rest_voiced,
                         'tuning_cents': utterance.tuning * 100,
                         'note_cents_median': float(np.median(np.abs(deviations))) if len(deviations) else None,
                         'note_cents_p95': float(np.percentile(np.abs(deviations), 95)) if len(deviations) else None})

            figure, axis = plt.subplots(figsize=(16, 4))
            axis.plot(times, np.where(voiced, values, np.nan), linewidth=0.7, color='0.5', label='F0')
            for note in utterance.notes:
                if note.rest:
                    axis.plot([note.start, note.end], [55, 55], color='0.85', linewidth=0.6)
                else:
                    axis.plot([note.start, note.end], [hz(note.pitch), hz(note.pitch)], linewidth=1.1,
                              color='tab:orange' if note.slur else 'tab:red')
            axis.set_yscale('log')
            axis.set_ylim(60, 1200)
            title = (f"{speaker}/{utterance.name}: {len(utterance.notes)} notes, rest "
                     f"{sum(1 for n in utterance.notes if n.rest)}, voiced covered {note_voiced}/{total}")
            axis.set_title(title)
            axis.legend(loc='upper right', fontsize=7)
            figure.tight_layout()
            figure.savefig(OUT / speaker / f"{utterance.name.replace('/', '__')}.png", dpi=90)
            plt.close(figure)
        print(f'{speaker}: reviewed {len(utterances)} recordings', flush=True)

    total_voiced = sum(row['voiced_frames'] for row in rows)
    total_rest = sum(row['rest_voiced'] for row in rows)
    total_outside = sum(row['voiced_outside_notes'] for row in rows)
    medians = [row['note_cents_median'] for row in rows if row['note_cents_median'] is not None]
    p95 = [row['note_cents_p95'] for row in rows if row['note_cents_p95'] is not None]
    summary = {'recordings': len(rows), 'voiced_frames': total_voiced,
               'voiced_outside_notes': total_outside,
               'rest_voiced': total_rest, 'rest_fraction': total_rest / max(total_voiced, 1),
               'note_cents_median_of_medians': float(np.median(medians)),
               'note_cents_p95_of_p95': float(np.median(p95)),
               'problems': problems}
    (OUT / 'summary.json').write_text(json.dumps({'summary': summary, 'recordings': rows}, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
