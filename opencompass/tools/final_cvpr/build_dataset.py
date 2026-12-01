"""Pack the final rhexis open-question samples into the dataset.json that GTABenchDataset reads.

    python tools/final_cvpr/build_dataset.py                       # all of samples_open/ -> dataset.json
    python tools/final_cvpr/build_dataset.py --keys 17,24 --out dataset_recheck.json

Samples are copied unchanged, in ascending key order. dataset.json must sit in the folder that holds clips/ and
frames_1fps/ (GTA's loader resolves file paths and gold tool arguments against it). Predictions are by row, so
<out>.keys.json records the original key of every row. Add later samples as a separate dataset file rather than
rebuilding this one: opencompass skips shards whose prediction file already exists.
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'data/Final_CVPR_clean/rhexis'

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=str(ROOT))
ap.add_argument('--keys', help='comma-separated keys (default: every sample)')
ap.add_argument('--out', default='dataset.json')
args = ap.parse_args()

root = Path(args.root)
keys = sorted((p.stem for p in (root / 'samples_open').glob('*.json')), key=int)
if args.keys:
    want = set(args.keys.split(','))
    missing = want - set(keys)
    assert not missing, f'no sample for keys {sorted(missing, key=int)}'
    keys = [k for k in keys if k in want]

data, problems = {}, []
for k in keys:
    (key, sample), = json.load(open(root / 'samples_open' / f'{k}.json')).items()
    assert key == k, (k, key)
    for f in sample['files']:
        if not (root / f['path']).exists():
            problems.append(f'{k}: missing file {f["path"]}')
    for m in sample['dialogs']:
        for call in m.get('tool_calls', []):
            if call['function']['name'] not in {t['name'] for t in sample['tools']}:
                problems.append(f'{k}: gold calls {call["function"]["name"]}, not in its tool list')
    data[k] = sample

assert not problems, '\n'.join(problems[:20])
out = root / args.out
json.dump(data, open(out, 'w'), ensure_ascii=False, indent=1)
json.dump(keys, open(str(out)[:-5] + '.keys.json', 'w'))
nframes = [len(os.listdir(root / f['path'])) for s in data.values() for f in s['files'] if f['type'] == 'image']
print(f'{len(data)} samples -> {out}; frames attached per question: min {min(nframes)}, max {max(nframes)}, '
      f'mean {sum(nframes) / len(nframes):.1f}')
