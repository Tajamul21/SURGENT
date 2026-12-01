"""Pack the clinician-reviewed expansion batch into data/Final_CVPR_clean (three new dataset folders, `rhexis/` untouched).

Source: data_old/clinician_review_batch_003 (the folder the CAT-Agent review tool exported, README says "batch 004") and
the clinician's review export of it. A trajectory is left out when he rated any thought "flag" / "wrong" / "incorrect" or
wrote a comment on the sample; everything else is kept (a blank rating counts as not flagged).

Output folders (same layout as data/Final_CVPR_clean/rhexis; GTABenchDataset needs integer keys, so a sample keeps the
`orig_key` of key_map.csv as its key; the batch key is kept in trajectories_open.jsonl as "batch_key"):
  rhexis_regen/    the rhexis trajectories regenerated after the first review (their keys are disjoint from rhexis/)
  phase_comment/   questions written from surgeon comments, on full Cataract-1K videos
  phase_timeline/  questions about when steps happen / how long they take, on full videos
Each holds dataset.json, dataset.keys.json, samples_open/<key>.json, trajectories_open.jsonl, toolmeta.json, README.txt
and the media its samples reference (clips/ frames_1fps/ or videos/ traj_frames/). Media are copied (symlinks do not
work on this mount) and the copy is resumable: a file already there with the same size is skipped.

Usage (from opencompass/):
  python tools/final_cvpr/pack_expansion.py --dry-run            # counts and bytes only, writes nothing
  python tools/final_cvpr/pack_expansion.py --no-media           # JSON, README and toolmeta only
  python tools/final_cvpr/pack_expansion.py --workers 8          # everything
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BATCH = Path('data_old/clinician_review_batch_003')
REVIEW = Path('data_old/catagent_traj_review_clinician_2026-11-06-21-34.json')
OUT = Path('data/Final_CVPR_clean')
TOOLMETA = OUT / 'rhexis' / 'toolmeta.json'
FOLDER = {'rhexis': 'rhexis_regen', 'phase_comment': 'phase_comment', 'phase_timeline': 'phase_timeline'}
BAD = {'flag', 'wrong', 'incorrect'}
BATCH_PREFIX = {'rhexis': 'rhexis', 'phase_comment': 'comment', 'phase_timeline': 'timeline'}   # key prefix per set
REF = re.compile(r'(?:clips|videos|frames_1fps|frames_48|traj_frames)/[A-Za-z0-9_./-]+')

READMES = {
    'rhexis': ('Rhexis open-question tool-use trajectories (GTA format) regenerated after the first clinician review '
               '(the clinician, 2026-11-01) and re-checked by him on 2026-11-05/06. Keys are the original rhexis keys and do not '
               'overlap those of ../rhexis, so the two can be merged by adding these samples to rhexis/dataset.json.\n'
               'Same answer format as rhexis (list of references or whitelist/blacklist), so the existing evaluator scores it.'),
    'phase_comment': ('Questions written from surgeon comments on full Cataract-1K videos, with tool-use trajectories (GTA format).\n'
                'The agent gets the full video only (no frame folder in "files"). gt_answer is {comment, canonical, rules}: '
                'rules are regexes from tools/phase_comment_qa; the current evaluator does not score this format yet.'),
    'phase_timeline': ('Questions about when surgical steps happen and how long they take, on full Cataract-1K videos, with tool-use '
                 'trajectories (GTA format). The agent gets the full video only (no frame folder in "files").\n'
                 'gt_answer is {kind, answer, ...} with kind in step / interval / number / choice / count / time; the answers and '
                 'tolerances come from phase_timeline_qa/gen_timeline_qa.py (see its README); the current evaluator does not '
                 'score this format yet.'),
}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def excluded_keys(batch_keys):
    """Batch keys with a non-ok thought rating or a sample comment in the review export, with the reason."""
    samples = json.loads(REVIEW.read_text())['samples']
    out = {}
    for k in batch_keys:
        v = samples.get(k)
        if v is None:
            continue
        ratings = {sid: st['thought']['v'] for sid, st in v['steps'].items()}
        notes = {sid: st['thought'].get('note', '') for sid, st in v['steps'].items() if st['thought'].get('note')}
        bad = {sid: r for sid, r in ratings.items() if r in BAD}
        if bad or v.get('comment'):
            out[k] = dict(ratings=bad, notes=notes, comment=v.get('comment', ''))
    return out


def referenced_paths(item):
    """Every media path a sample refers to: its files, plus any in the gold dialogs (tool arguments and outputs)."""
    paths = set()
    for f in item['files']:
        paths.add(f['path'].rstrip('/'))
    text = json.dumps(item['dialogs'], ensure_ascii=False)
    for m in REF.findall(text):
        paths.add(m.rstrip('.,)/'))
    return paths


def copy_task(src, dst):
    """Copy a file (or a folder) unless the same size is already there; returns bytes copied."""
    src, dst = Path(src), Path(dst)
    if src.is_dir():
        n = 0
        for f in src.rglob('*'):
            if f.is_file():
                n += copy_task(f, dst / f.relative_to(src))
        return n
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.part')
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return dst.stat().st_size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-media', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--expect', default='17,349,797', help='expected kept counts rhexis,comment,timeline (checked)')
    args = ap.parse_args()

    rows = list(csv.DictReader(open(BATCH / 'key_map.csv')))
    excl = excluded_keys([r['key'] for r in rows])
    kept = [r for r in rows if r['key'] not in excl]
    by_set = {s: sorted([r for r in kept if r['set'] == s], key=lambda r: int(r['orig_key'])) for s in FOLDER}
    counts = {s: len(v) for s, v in by_set.items()}
    print(f'batch {len(rows)} trajectories, excluded {len(excl)}: {sorted(excl)}', file=sys.stderr)
    print(f'kept per set: {counts} (total {sum(counts.values())})', file=sys.stderr)
    expect = dict(zip(FOLDER, map(int, args.expect.split(','))))   # rhexis, phase_comment, phase_timeline
    if counts != expect:
        sys.exit(f'kept counts {counts} differ from --expect {expect}; nothing written')
    for s, v in by_set.items():
        ids = [int(r['orig_key']) for r in v]
        assert len(ids) == len(set(ids)), f'{s}: duplicate orig_key'

    batch_traj = {t['key']: t for t in read_jsonl(BATCH / 'trajectories_open.jsonl')}
    rhexis_keys = set(json.loads((OUT / 'rhexis' / 'dataset.json').read_text()))
    clash = rhexis_keys & {r['orig_key'] for r in by_set['rhexis']}
    assert not clash, f'rhexis_regen keys clash with rhexis: {sorted(clash)}'

    copies = {}          # dst -> src (relative to the batch folder)
    for s, v in by_set.items():
        folder = OUT / FOLDER[s]
        dataset, traj_lines = {}, []
        for r in v:
            obj = json.loads((BATCH / 'samples_open' / f'{r["key"]}.json').read_text())
            assert list(obj) == [r['key']], (r['key'], list(obj))
            item = obj[r['key']]
            dataset[r['orig_key']] = item
            t = dict(batch_traj[r['key']])
            t['batch_key'], t['key'] = t['key'], r['orig_key']
            traj_lines.append(t)
            for p in referenced_paths(item):
                if (BATCH / p).exists():
                    copies[folder / p] = BATCH / p
                else:
                    print(f'  WARNING {r["key"]}: referenced {p} is not in the batch folder', file=sys.stderr)
            case = re.search(r'case_\d+', item['files'][0]['path'])
            if s != 'rhexis' and case and (BATCH / 'traj_frames' / case.group()).exists():
                copies[folder / 'traj_frames' / case.group()] = BATCH / 'traj_frames' / case.group()
        if args.dry_run:
            continue
        for sub in ('samples_open',):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        for k, item in dataset.items():
            (folder / 'samples_open' / f'{k}.json').write_text(json.dumps({k: item}, ensure_ascii=False))
        (folder / 'dataset.json').write_text(json.dumps(dataset, ensure_ascii=False))
        (folder / 'dataset.keys.json').write_text(json.dumps(list(dataset)))
        (folder / 'trajectories_open.jsonl').write_text(
            ''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in traj_lines))
        shutil.copyfile(TOOLMETA, folder / 'toolmeta.json')
        (folder / 'README.txt').write_text(
            f'{FOLDER[s]}: {len(dataset)} trajectories (batch {BATCH_PREFIX[s]}_*), clinician-reviewed by the clinician (review export '
            f'2026-11-06). Left out of the {len(by_set[s]) + sum(k.startswith(BATCH_PREFIX[s] + "_") for k in excl)} reviewed: '
            f'{sorted(k for k in excl if k.startswith(BATCH_PREFIX[s] + "_")) or "none"} (rated flag/wrong).\n'
            f'Source: data_old/clinician_review_batch_003 (key_map.csv: batch key -> orig_key; the sample key here is orig_key).\n'
            f'- samples_open/<key>.json, dataset.json, dataset.keys.json: GTA samples {{tools, files, dialogs, gt_answer}}\n'
            f'- trajectories_open.jsonl: key, batch_key, vqid, status, concerns (generator notes), regenerated_after_review\n'
            f'- toolmeta.json: the 20 tools (copy of rhexis/toolmeta.json), for step-by-step mode\n'
            f'{READMES[s]}\nPacked by tools/final_cvpr/pack_expansion.py.\n')
    if not args.dry_run:
        (OUT / 'excluded_after_review.json').write_text(json.dumps(excl, indent=1, ensure_ascii=False))

    dirs = [d for d, s in copies.items() if s.is_dir()]   # a folder task already covers the files inside it
    copies = {d: s for d, s in copies.items() if s.is_dir() or not any(d.is_relative_to(x) for x in dirs)}

    size = {d: sum(f.stat().st_size for f in ([s] if s.is_file() else [x for x in s.rglob('*') if x.is_file()]))
            for d, s in copies.items()} if args.dry_run else None
    if args.dry_run:
        print(f'media: {len(copies)} files/folders, {sum(size.values()) / 1e9:.1f} GB to copy (dry run: nothing written)')
        return
    if args.no_media:
        print('JSON written; media skipped (--no-media)')
        return
    todo = list(copies.items())
    print(f'copying {len(todo)} media items with {args.workers} workers', file=sys.stderr)
    t0, done, nbytes = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(copy_task, src, dst): dst for dst, src in todo}
        for fut in as_completed(futs):
            try:
                nbytes += fut.result()
            except Exception as e:  # noqa: BLE001  (one retry; the .part file is replaced)
                dst = futs[fut]
                print(f'  retry {dst}: {type(e).__name__}: {e}', file=sys.stderr)
                nbytes += copy_task(copies[dst], dst)
            done += 1
            if done % 25 == 0 or done == len(todo):
                el = time.time() - t0
                print(f'  {done}/{len(todo)}  {nbytes / 1e9:.1f} GB  {nbytes / 1e6 / max(el, 1):.0f} MB/s  {el / 60:.1f} min',
                      file=sys.stderr)
    print('done')


if __name__ == '__main__':
    main()
