"""Build ONE dataset folder with every Final_CVPR_clean sample, in GTA's layout (one json, toolmeta, media):

  data/Final_CVPR_clean/all/
    dataset.json        all samples {key: {tools, files, dialogs, gt_answer, set, orig_key}}, sorted by key
    toolmeta.json       the 20 tools (for step-by-step mode)
    key_map.csv         key, set, orig_key, vqid, batch_key (maps every key back to its source folder)
    trajectories_open.jsonl, README.txt
    clips/ frames_1fps/ (rhexis)   videos/ traj_frames/ (phase_comment, phase_timeline)

Sources (all under data/Final_CVPR_clean, left untouched): rhexis (576) + rhexis_regen (17) -> 593 rhexis samples that keep
their own keys; phase_comment keys + 1000; phase_timeline keys + 2000 (GTABenchDataset needs unique integer keys).
So key < 1000: rhexis, 1000-1999: phase_comment, >= 2000: phase_timeline; dataset.json order is key order.
Media are HARD-LINKED from the source folders (no second copy; falls back to copying where links are not possible), so
run this on the storage host:  ssh <storage host> 'cd <opencompass> && python3 tools/final_cvpr/build_all.py'.
File paths inside the samples are unchanged (relative to the dataset root), so nothing in the dialogs is rewritten.
"""
import csv
import json
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_expansion import referenced_paths  # noqa: E402

OUT = Path('data/Final_CVPR_clean')
DEST = OUT / 'all'
SETS = [  # folder, set name, key offset, media folders
    ('rhexis', 'rhexis', 0, ('clips', 'frames_1fps')),
    ('rhexis_regen', 'rhexis', 0, ('clips', 'frames_1fps')),
    ('phase_comment', 'phase_comment', 1000, ('videos', 'traj_frames')),
    ('phase_timeline', 'phase_timeline', 2000, ('videos', 'traj_frames')),
    ('gpt_generated', 'gpt_generated', 3000, ('videos', 'frames_48')),
]
EXCLUDE_FILE = OUT / 'excluded_after_qa_check.json'   # {set folder: {orig key: reason}}: left out of all/, kept in the set folders


def load_excluded():
    return {f: {int(k): r for k, r in v.items()} for f, v in json.loads(EXCLUDE_FILE.read_text()).items()} \
        if EXCLUDE_FILE.exists() else {}


SHUFFLE_SEED = 0   # fixed: the row order of dataset.json is reproducible
EXPECT = {'rhexis_regen': 17, 'rhexis': 576, 'phase_comment': 349, 'phase_timeline': 797, 'gpt_generated': 171}


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        if dst.stat().st_size != src.stat().st_size:
            raise RuntimeError(f'{dst} exists with another size than {src}')
        return 'kept'
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return 'linked'
    except OSError:
        shutil.copyfile(src, dst)
        return 'copied'


def main():
    DEST.mkdir(exist_ok=True)
    dataset, rows, traj = {}, [], []
    excluded = load_excluded()
    for folder, setname, offset, _ in SETS:
        d = OUT / folder
        ds = json.loads((d / 'dataset.json').read_text())
        assert len(ds) == EXPECT[folder], f'{folder}: {len(ds)} samples, expected {EXPECT[folder]}'
        tr = {t['key']: t for t in map(json.loads, (d / 'trajectories_open.jsonl').read_text().splitlines())}
        for k, item in ds.items():
            if int(k) in excluded.get(folder, {}):
                continue
            key = int(k) + offset
            assert key not in dataset, f'key {key} used twice ({folder})'
            dataset[key] = dict(item, set=setname, orig_key=int(k))
            t = tr.get(k, {})
            rows.append(dict(key=key, set=setname, orig_key=int(k), vqid=t.get('vqid', ''), batch_key=t.get('batch_key', '')))
            traj.append(dict(t, key=str(key), orig_key=int(k), set=setname))
    # dataset.json lists the samples in a fixed random order (seed SHUFFLE_SEED), so every shard of 50 holds a mix of sets and
    # no set sits at the end of a run. Keys are unchanged; key_map.csv and trajectories_open.jsonl stay sorted by key.
    order = sorted(dataset)
    random.Random(SHUFFLE_SEED).shuffle(order)
    dataset = {str(k): dataset[k] for k in order}
    rows.sort(key=lambda r: r['key'])
    traj.sort(key=lambda t: int(t['key']))

    (DEST / 'dataset.json').write_text(json.dumps(dataset, indent=2, ensure_ascii=False))   # GTA's format
    (DEST / 'trajectories_open.jsonl').write_text(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in traj))
    with open(DEST / 'key_map.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['key', 'set', 'orig_key', 'vqid', 'batch_key'])
        w.writeheader()
        w.writerows(rows)
    shutil.copyfile(OUT / 'rhexis' / 'toolmeta.json', DEST / 'toolmeta.json')

    counts = {'linked': 0, 'copied': 0, 'kept': 0}
    for folder, _, _, media in SETS:
        for sub in media:
            for f in (OUT / folder / sub).rglob('*'):
                if f.is_file():
                    counts[link_or_copy(f, DEST / f.relative_to(OUT / folder))] += 1

    by_set = {s: sum(1 for r in rows if r['set'] == s) for s in ('rhexis', 'phase_comment', 'phase_timeline', 'gpt_generated')}
    (DEST / 'README.txt').write_text(
        f'Final_CVPR_clean, all samples in one folder (GTA layout): {len(dataset)} trajectories.\n'
        f'  rhexis        {by_set["rhexis"]}  keys 1-798   (the 576 final + the 17 regenerated and re-checked after the clinician review)\n'
        f'  phase_comment {by_set["phase_comment"]}  keys 1000+  (comment key + 1000): questions from surgeon comments on full videos\n'
        f'  phase_timeline {by_set["phase_timeline"]}  keys 2000+  (timeline key + 2000): when / how long steps happen, on full videos\n'
        f'  gpt_generated {by_set["gpt_generated"]}  keys 3000+  (position + 3000): final batch (lmm_raw / lmm_skill / lmm_phase / cataract1k / cataract101), full videos + 48 frames\n'
        'key_map.csv maps every key to its set, original key, vqid and batch key.\n'
        'dataset.json items: tools, files, dialogs, gt_answer (+ set, orig_key). gt_answer shapes: list (rhexis open answer),\n'
        '{whitelist, blacklist} (rhexis yes/no), {kind, answer, ...} (phase_timeline), {comment, canonical, rules} (phase_comment).\n'
        'Phase samples list only the full video in "files": the agent finds what it needs with its tools (by design).\n'
        'Left out after the clinician review (rated flag/wrong): rhexis_114, rhexis_410, comment_80, comment_163, comment_179\n'
        '(see ../excluded_after_review.json). Media are hard links to the per-set folders next to this one (tools/final_cvpr/build_all.py).\n')

    # check: every media path a sample refers to is here and the sizes match the source folders
    problems, checked = [], 0
    src_of = {s: OUT / folder for folder, s, _, _ in SETS}
    for key, item in dataset.items():
        src_root = OUT / next(f for f, s, off, _ in SETS if s == item['set'] and int(key) - off == item['orig_key']
                              and (OUT / f / 'samples_open' / f'{item["orig_key"]}.json').exists())
        for p in referenced_paths(item):
            checked += 1
            dst, src = DEST / p, src_root / p
            if not dst.exists():
                problems.append(f'missing {p} (key {key})')
            elif src.is_file() and dst.stat().st_size != src.stat().st_size:
                problems.append(f'size differs {p}')
    print(f'{len(dataset)} samples {by_set} | media files {counts} | references checked {checked} | problems {len(problems)}')
    for p in problems[:10]:
        print('  ', p)
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
