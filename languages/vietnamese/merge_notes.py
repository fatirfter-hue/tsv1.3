import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=Path, required=True, help='transcriptions.csv from prepare.py')
parser.add_argument('--notes', type=Path, required=True, help='notes.csv from GAME')
args = parser.parse_args()
DATASET, NOTES = args.dataset, args.notes

rows = list(csv.DictReader(DATASET.open(encoding='utf-8')))
notes = {row['name']: row for row in csv.DictReader(NOTES.open(encoding='utf-8'))}
for row in rows:
    found = notes[row['name']]
    if (found['ph_seq'], found['ph_num']) != (row['ph_seq'], row['ph_num']):
        raise SystemExit(f"{row['name']}: GAME changed ph_seq/ph_num")
    for column in ('note_seq', 'note_dur', 'note_slur'):
        row[column] = found[column]
with DATASET.open('w', newline='', encoding='utf-8') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(len(rows), 'rows with notes')
