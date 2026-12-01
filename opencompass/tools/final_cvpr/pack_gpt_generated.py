"""Pack the final batch into data/Final_CVPR_clean/gpt_generated (run from opencompass/, ideally on the storage host).

Source: data_old/clinician_review_004 (215 trajectories on questions a clinician selected; README there) and the review exports of
the clinician. A sample is kept when
  1. it is new in the 2026-11-09 review export (not in the 2026-11-06 one),
  2. the clinician rated none of its steps flag / wrong / incorrect and left no comment on it,
  3. the question-and-answer check (tools/final_cvpr/qa_sanity_check.py, GPT-6 Astra) did not flag it (flags_final_batch.csv).
That leaves 215 -> 174 -> 171 samples.

Output (same layout as the other Final_CVPR_clean sets; GTABenchDataset needs integer keys, so a sample's key is its position
0..170 in the sorted batch key, the batch key is kept in trajectories_open.jsonl and key_map.csv):
  gpt_generated/dataset.json, dataset.keys.json, samples_open/<key>.json, trajectories_open.jsonl, key_map.csv, toolmeta.json,
  README.txt, videos/ and frames_48/ (only what the kept samples reference; hard links, no copy)
Re-running is safe: existing files of the same size are kept.
"""
import csv
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_all import link_or_copy  # noqa: E402
from pack_expansion import referenced_paths  # noqa: E402

SRC = Path('data_old/clinician_review_004')
REVIEW_NEW = Path('data_old/catagent_traj_review_clinician_2026-11-09-22-43.json')
REVIEW_OLD = Path('data_old/catagent_traj_review_clinician_2026-11-06-21-34.json')
QA_FLAGS = Path('outputs/qa_check_final_batch/flags_final_batch.csv')
OUT = Path('data/Final_CVPR_clean/gpt_generated')
TOOLMETA = Path('data/Final_CVPR_clean/rhexis/toolmeta.json')
BAD = {'flag', 'wrong', 'incorrect'}


def main():
    new = json.loads(REVIEW_NEW.read_text())['samples']
    old = json.loads(REVIEW_OLD.read_text())['samples']
    astra = {r['key'] for r in csv.DictReader(open(QA_FLAGS, encoding='utf-8-sig'))}
    new_keys = [k for k in new if k not in old]
    clinician_ok = [k for k in new_keys if not new[k].get('comment')
                and not any(st['thought']['v'] in BAD for st in new[k]['steps'].values())]
    keep = sorted(k for k in clinician_ok if k not in astra)
    print(f'new {len(new_keys)} -> the clinician clean {len(clinician_ok)} -> after the Astra QA flags {len(keep)}', file=sys.stderr)
    assert (len(new_keys), len(clinician_ok), len(keep)) == (215, 174, 171), 'unexpected counts, nothing written'

    traj = {}
    for line in (SRC / 'trajectories_open.jsonl').read_text().splitlines():
        if line.strip():
            t = json.loads(line)
            traj[t['key']] = t

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'samples_open').mkdir(exist_ok=True)
    dataset, traj_lines, rows, media = {}, [], [], {}
    for i, bk in enumerate(keep):
        item = json.loads((SRC / 'samples_open' / f'{bk}.json').read_text())[bk]
        t = traj.get(bk, {})
        item = dict(item, source=t.get('dataset') or bk.split('__')[0], batch_key=bk)
        dataset[str(i)] = item
        traj_lines.append(dict(t, key=str(i), orig_key=i, batch_key=bk, vqid=bk, set='gpt_generated'))
        rows.append(dict(key=i, source=item['source'], batch_key=bk))
        (OUT / 'samples_open' / f'{i}.json').write_text(json.dumps({str(i): item}, ensure_ascii=False))
        for p in referenced_paths(item):
            media[p] = SRC / p

    (OUT / 'dataset.json').write_text(json.dumps(dataset, indent=2, ensure_ascii=False))
    (OUT / 'dataset.keys.json').write_text(json.dumps(list(dataset)))
    (OUT / 'trajectories_open.jsonl').write_text(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in traj_lines))
    with open(OUT / 'key_map.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['key', 'source', 'batch_key'])
        w.writeheader()
        w.writerows(rows)
    shutil.copyfile(TOOLMETA, OUT / 'toolmeta.json')

    counts, missing = {'linked': 0, 'copied': 0, 'kept': 0}, []
    for p, src in sorted(media.items()):
        if not src.exists():
            missing.append(p)
            continue
        files = [f for f in src.rglob('*') if f.is_file()] if src.is_dir() else [src]
        for f in files:
            counts[link_or_copy(f, OUT / p / f.relative_to(src) if src.is_dir() else OUT / p)] += 1
    by_src = {}
    for r in rows:
        by_src[r['source']] = by_src.get(r['source'], 0) + 1
    (OUT / 'README.txt').write_text(
        f'gpt_generated: {len(dataset)} trajectories (GTA format) from the final batch (data_old/clinician_review_004: questions '
        f'selected by a clinician, 2026-11-07), by source {by_src}.\n'
        'Kept after three steps: (1) new in the 2026-11-09 review of the clinician; (2) none of its steps rated flag / wrong and no '
        'comment on the sample; (3) not flagged by the question-and-answer check of GPT-6 Astra (it saw only the question and the '
        'gold answer; tools/final_cvpr/qa_sanity_check.py). 215 -> 174 -> 171.\n'
        'Left out: the 41 the clinician flagged (mostly "step not needed") and the 3 Astra flagged '
        '(lmm_raw RV_0065 q1, RV_0076 q2, RV_0169 q1: false-premise questions).\n'
        '- samples_open/<key>.json, dataset.json, dataset.keys.json: GTA samples {tools, files, dialogs, gt_answer} + source, batch_key\n'
        '- key_map.csv: key -> source and batch key; trajectories_open.jsonl: key, batch_key, concerns, dataset, batch, edits\n'
        '- toolmeta.json: the 20 tools; videos/ and frames_48/: media (hard links to data_old/clinician_review_004)\n'
        'gt_answer: a list with the reference answer (130 samples, scored by the NLI scorer like the open rhexis questions) or '
        '{whitelist, blacklist} (41 samples, scored by the regex check like the yes/no rhexis questions).\n'
        'Packed by tools/final_cvpr/pack_gpt_generated.py.\n')
    print(f'wrote {len(dataset)} samples to {OUT} | media {counts} | referenced paths missing in source: {len(missing)} {missing[:5]}')
    sys.exit(1 if missing else 0)


if __name__ == '__main__':
    main()
