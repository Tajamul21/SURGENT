"""Pick N judged trajectories for a clinician rating study and write a shareable folder.

  python tools/final_cvpr/make_clinician_sample.py --n 20 --seed 2026 \
         --out ../clinician_judge_20 --key ../clinician_judge_20_KEY_DO_NOT_SHARE.csv

Pool: the end-to-end trajectories of GPT-6 Astra, MedGemma-27B and Qwen3.8-27B on the 200-question subset, as scored by the
Gemini 2.5 Flash Lite judge (reasoning_direct[_subset200]). Sampling, fixed seed: --n-abs cases where every tool call failed (the
only cases where ABS applies), the rest stratified by question set, one trajectory per question, models balanced.
Each sample is rendered with the judge's own functions (judge_reasoning.py), so the clinician reads exactly what the
judge read. The shared folder has no model names and no judge scores; those go to --key only.
"""
import argparse
import collections
import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, 'tools/final_cvpr')
import judge_reasoning as JR  # noqa: E402

ROOT = Path('outputs/final_run')
MODELS = {   # model folder -> (run folder with predictions, judge folder)
    # (run, judge folder, prediction file name): full runs are filtered to the 200-question subset by key
    'gpt-6-astra': ('gpt-6-astra/end200/gpt-6-astra-final_subset200_merged', 'gpt-6-astra/reasoning_direct_subset200/gpt-6-astra-final', 'final_subset200_end'),
    'medgemma-27b-it': ('medgemma-27b-it/end/medgemma-27b-it-final_all_20261111_150405', 'medgemma-27b-it/reasoning_direct/medgemma-27b-it-final', 'final_all_end'),
    'qwen3.8-27b': ('qwen3.8-27b/end/qwen3.8-27b-final_all_20261110_232738', 'qwen3.8-27b/reasoning_direct/qwen3.8-27b-final', 'final_all_end'),
}
JUDGED = ['EG', 'SWC', 'IAF', 'CFR', 'ABS', 'SCR_R']
SET_NAME = {'rhexis': 'Capsulorhexis clip', 'phase_comment': 'Surgeon comment (full video)',
            'phase_timeline': 'Timeline (full video)', 'gpt_generated': 'Generated question (full video)'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--n-abs', type=int, default=4)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--out', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--paired', action='store_true', help='every model on the same --n questions (n x models cases), '
                    'shuffled so that answers to the same question are never next to each other')
    args = ap.parse_args()
    rng = random.Random(args.seed)
    data_dir = 'data/Final_CVPR_clean/all'
    data_root = str(Path(data_dir).absolute())
    samples = JR.load_dataset(data_dir, 'dataset_subset200.json')
    sets = {k: v['set'] for k, v in json.loads(Path(data_dir, 'dataset.json').read_text()).items()}

    pool = []   # (model, sample, steps, judge scores, applicability)
    full = JR.load_dataset(data_dir, 'dataset.json')
    sub_keys = [s['key'] for s in samples]
    for m, (run, jdir, dname) in MODELS.items():
        files = JR.find_prediction_files(str(ROOT / run), dname)
        preds = JR.load_predictions(next(iter(files.values())))
        if dname == 'final_all_end':          # full run: keep the subset questions, in subset order
            assert len(preds) == len(full) and all(q.strip() == s['question'].strip() for (q, _), s in zip(preds, full)), m
            by = {s['key']: p for s, p in zip(full, preds)}
            preds = [by[k] for k in sub_keys]
        assert len(preds) == len(samples) and all(q.strip() == s['question'].strip() for (q, _), s in zip(preds, samples)), m
        scores = {r['key']: r for r in csv.DictReader(open(ROOT / jdir / 'scores.csv'))}
        for s, (_, steps) in zip(samples, preds):
            sk = {met: JR.skip_reason(met, steps) for met in JUDGED}
            appl = {met: sk[met] is None for met in JUDGED}
            auto = {met: sk[met][0] for met in JUDGED if sk[met] is not None and sk[met][0] is not None}   # e.g. no final answer -> CFR 0
            pool.append(dict(model=m, s=s, steps=steps, judge=scores[s['key']], appl=appl, auto=auto, set=sets[s['key']]))

    picked, used_q = [], set()
    model_count = collections.Counter()

    # 1) ABS cases: every tool call failed; spread over the models that have them
    abs_pool = [c for c in pool if c['appl']['ABS']]
    per_model = collections.defaultdict(list)
    for c in abs_pool:
        per_model[c['model']].append(c)
    for m in per_model:
        rng.shuffle(per_model[m])
    while len(picked) < args.n_abs:
        for m in sorted(per_model, key=lambda m: model_count[m]):
            c = next((c for c in per_model[m] if c['s']['key'] not in used_q), None)
            if c and len(picked) < args.n_abs:
                picked.append(c); used_q.add(c['s']['key']); model_count[m] += 1
    # 2) the rest: proportional to the question sets of the subset (at least 2 each), models balanced
    rest = args.n - len(picked)
    set_n = collections.Counter(sets[s['key']] for s in samples)
    alloc = {k: max(2, round(rest * v / len(samples))) for k, v in set_n.items()}
    while sum(alloc.values()) > rest:
        alloc[max(alloc, key=alloc.get)] -= 1
    while sum(alloc.values()) < rest:
        alloc[max(set_n, key=lambda k: set_n[k] / len(samples) * rest - alloc[k])] += 1
    for st, k in alloc.items():
        cands = [c for c in pool if c['set'] == st and not c['appl']['ABS']]
        got = 0
        rng.shuffle(cands)
        for c in sorted(cands, key=lambda c: model_count[c['model']]):
            if got >= k:
                break
            if c['s']['key'] in used_q:
                continue
            # keep the models balanced as we go
            if model_count[c['model']] > min(model_count[x] for x in MODELS):
                continue
            picked.append(c); used_q.add(c['s']['key']); model_count[c['model']] += 1; got += 1
        for c in cands:     # if balancing left the stratum short, fill it from any model
            if got >= k:
                break
            if c['s']['key'] not in used_q:
                picked.append(c); used_q.add(c['s']['key']); model_count[c['model']] += 1; got += 1
    rng.shuffle(picked)
    if args.paired:     # the same questions for every model
        qs = [c['s']['key'] for c in picked]
        picked = [c for c in pool if c['s']['key'] in set(qs)]
        for _ in range(10000):
            rng.shuffle(picked)
            if all(a['s']['key'] != b['s']['key'] for a, b in zip(picked, picked[1:])):
                break

    out = Path(args.out)
    (out / 'samples').mkdir(parents=True, exist_ok=True)
    sheet, key_rows, combined = [], [], []
    for i, c in enumerate(picked, 1):
        sid = f'S{i:02d}'
        s = c['s']
        parts = JR._context(('evidence', 'trajectory'), s, c['steps'], data_root)
        appl = c['appl']
        rate = ', '.join(m for m in JUDGED if appl[m])
        auto = c['auto']
        na = ', '.join(m for m in JUDGED if not appl[m] and m not in auto) or 'none'
        fixed = ', '.join(f'{m} = {v:g}' for m, v in auto.items())
        head = (f'# Sample {sid}\n\nQuestion type: {SET_NAME[c["set"]]}\n'
                f'Metrics to rate: {rate}\nNot applicable (leave N/A): {na}\n'
                + (f'Already scored by rule (the agent gave no final answer): {fixed}\n' if fixed else ''))
        body = head + '\n' + '\n\n'.join(parts) + '\n'
        # server paths (with an account name) inside failed-call messages: keep only the path inside the dataset
        body = re.sub(r'/home/[^\s"\\]*?/Final_CVPR_clean/all/', '', body)
        body = re.sub(r'/home/[^\s"\\,)\]]*/([^/\s"\\,)\]]+)', r'\1', body)   # other server paths: file name only
        (out / 'samples' / f'{sid}.txt').write_text(body)
        combined.append(body)
        sheet.append(dict(sample_id=sid, question_type=SET_NAME[c['set']],
                          **{m: ('' if appl[m] else f'{c["auto"][m]:g} (no final answer)' if m in c['auto'] else 'N/A') for m in JUDGED}, rater_confidence_1to5='', comments=''))
        j = c['judge']
        key_rows.append(dict(sample_id=sid, model=c['model'], question_key=s['key'], set=c['set'], video=s['video'],
                             **{f'judge_{m}': j.get(m, '') for m in JUDGED},
                             **{f'applies_{m}': int(appl[m]) for m in JUDGED}))
    (out / 'ALL_SAMPLES.txt').write_text('\n\n' + ('=' * 100 + '\n\n').join(combined))
    with open(out / 'rating_sheet.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader(); w.writerows(sheet)
    with open(args.key, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0]))
        w.writeheader(); w.writerows(key_rows)
    print('models', dict(collections.Counter(c['model'] for c in picked)))
    print('sets', dict(collections.Counter(c['set'] for c in picked)))
    print('applicable', {m: sum(c['appl'][m] for c in picked) for m in JUDGED})
    print('wrote', out, 'and', args.key)


if __name__ == '__main__':
    main()
