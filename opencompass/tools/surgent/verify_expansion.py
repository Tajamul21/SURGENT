"""Check the folders written by pack_expansion.py against the batch they came from (run from opencompass/, any host).

For rhexis_regen / phase_comment / phase_timeline: dataset.json, dataset.keys.json, samples_open/ and trajectories_open.jsonl
agree; keys are integers, unique and (rhexis_regen) disjoint from rhexis; no excluded sample is present; every media path a
sample refers to exists and every copied file has the size of its source; no half-copied .part file is left.
Exit code 1 if anything is wrong.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_expansion import BATCH, FOLDER, OUT, referenced_paths  # noqa: E402


def main():
    excluded = set(json.loads((OUT / 'excluded_after_review.json').read_text()))
    rhexis_keys = set(json.loads((OUT / 'rhexis' / 'dataset.json').read_text()))
    problems, total = [], 0
    for name in FOLDER.values():
        d = OUT / name
        ds = json.loads((d / 'dataset.json').read_text())
        keys = json.loads((d / 'dataset.keys.json').read_text())
        sample_files = sorted(p.stem for p in (d / 'samples_open').glob('*.json'))
        traj = [json.loads(line) for line in (d / 'trajectories_open.jsonl').read_text().splitlines() if line.strip()]
        ok = (list(ds) == keys and sorted(ds) == sorted(sample_files) and sorted(t['key'] for t in traj) == sorted(ds))
        if not ok:
            problems.append(f'{name}: dataset.json / keys / samples_open / trajectories_open.jsonl disagree')
        if not all(k.isdigit() for k in ds) or len(set(ds)) != len(ds):
            problems.append(f'{name}: keys must be unique integers')
        bad = [t['batch_key'] for t in traj if t['batch_key'] in excluded]
        if bad:
            problems.append(f'{name}: excluded samples present: {bad}')
        if name == 'rhexis_regen' and rhexis_keys & set(ds):
            problems.append(f'{name}: keys clash with rhexis: {sorted(rhexis_keys & set(ds))}')
        checked, nbytes, missing, wrong = set(), 0, 0, 0

        def check(src, dst):
            nonlocal nbytes, missing, wrong
            if not dst.exists():
                missing += 1
                problems.append(f'{name}: missing {dst}')
            elif dst.stat().st_size != src.stat().st_size:
                wrong += 1
                problems.append(f'{name}: size differs {dst}')
            else:
                nbytes += dst.stat().st_size

        for k, item in ds.items():
            paths = set(referenced_paths(item))
            case = re.search(r'case_\d+', item['files'][0]['path'])
            if name != 'rhexis_regen' and case and (BATCH / 'traj_frames' / case.group()).exists():
                paths.add(f'traj_frames/{case.group()}')
            for p in paths - checked:
                checked.add(p)
                src, dst = BATCH / p, d / p
                if src.is_dir():
                    for sf in src.rglob('*'):
                        if sf.is_file():
                            check(sf, dst / sf.relative_to(src))
                else:
                    check(src, dst)
        parts = list(d.rglob('*.part'))
        if parts:
            problems.append(f'{name}: {len(parts)} half-copied .part files, e.g. {parts[0]}')
        total += len(ds)
        print(f'{name:15s} samples {len(ds):4d} | media paths checked {len(checked):4d} | {nbytes / 1e9:6.1f} GB verified | '
              f'missing {missing} size-mismatch {wrong} .part {len(parts)}')
    print(f'total samples {total}')
    if problems:
        print(f'{len(problems)} PROBLEMS:', *problems[:15], sep='\n  ')
        sys.exit(1)
    print('ALL OK')


if __name__ == '__main__':
    main()
