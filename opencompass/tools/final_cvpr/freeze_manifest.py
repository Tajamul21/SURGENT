"""Write data/Final_CVPR_clean/all/FREEZE.json: what the final experiments run on (run from opencompass/, ideally on the storage host).

Records the sample counts per set, the SHA-256 of the dataset and its companion files, the number of media files, and the SHA-256 of
the code and configs that define the evaluation (run config, dataset config, agent wrapper, graders, evaluator, tool metadata).
It changes nothing else. Check later that nothing moved:  python tools/final_cvpr/freeze_manifest.py --check
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ALL = Path('data/Final_CVPR_clean/all')
OUT = ALL / 'FREEZE.json'
CODE = ['configs/eval_final_cvpr.py', 'configs/datasets/final_cvpr_all.py', 'opencompass/models/lagent.py',
        'opencompass/models/openai_api.py', 'opencompass/datasets/gta_bench.py', 'opencompass/datasets/phase_grading.py',
        'tools/final_cvpr/build_all.py', 'tools/final_cvpr/pack_gpt_generated.py', 'tools/final_cvpr/qa_sanity_check.py',
        'tools/final_cvpr/judge_reasoning.py', 'tools/final_cvpr/reasoning_prompts.py']
DATA = ['dataset.json', 'key_map.csv', 'toolmeta.json', 'trajectories_open.jsonl', 'README.txt']
EXTRA = ['data/Final_CVPR_clean/excluded_after_review.json', 'data/Final_CVPR_clean/excluded_after_qa_check.json']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build():
    d = json.loads((ALL / 'dataset.json').read_text())
    media = {sub: sum(1 for _ in (ALL / sub).rglob('*') if _.is_file()) for sub in sorted(os.listdir(ALL))
             if (ALL / sub).is_dir() and sub != 'samples_open'}
    return dict(
        created=time.strftime('%Y-%m-%d %H:%M:%S %Z'),
        samples=len(d), row_order_sha256=hashlib.sha256('\n'.join(d).encode()).hexdigest(), by_set=dict(collections.Counter(v['set'] for v in d.values())),
        key_ranges={s: [min(int(k) for k, v in d.items() if v['set'] == s), max(int(k) for k, v in d.items() if v['set'] == s)]
                    for s in sorted({v['set'] for v in d.values()})},
        answer_shapes=dict(collections.Counter(
            ('list' if isinstance(v['gt_answer'], list) else ('whitelist' if 'whitelist' in v['gt_answer'] else
                                                              ('timeline' if 'kind' in v['gt_answer'] else
                                                               ('comment' if 'rules' in v['gt_answer'] else 'other'))))
            for v in d.values())),
        data_sha256={f: sha(ALL / f) for f in DATA if (ALL / f).exists()},
        extra_sha256={Path(f).name: sha(f) for f in EXTRA if os.path.exists(f)},
        media_files=media,
        code_sha256={f: sha(f) for f in CODE if os.path.exists(f)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true', help='compare the current files with FREEZE.json')
    args = ap.parse_args()
    cur = build()
    if args.check:
        fz = json.loads(OUT.read_text())
        bad = [f'{sec}.{k}' for sec in ('data_sha256', 'extra_sha256', 'code_sha256') for k, v in fz[sec].items()
               if cur[sec].get(k) != v]
        bad += [k for k in ('samples', 'by_set', 'media_files', 'row_order_sha256') if cur[k] != fz.get(k)]
        print('FREEZE OK: nothing changed since', fz['created'] if not bad else '')
        if bad:
            sys.exit('CHANGED since the freeze: ' + ', '.join(bad))
        return
    OUT.write_text(json.dumps(cur, indent=1))
    print(json.dumps({k: cur[k] for k in ('created', 'samples', 'by_set', 'answer_shapes', 'media_files')}, indent=1))
    print('dataset.json sha256:', cur['data_sha256']['dataset.json'])
    print('written', OUT)


if __name__ == '__main__':
    main()
