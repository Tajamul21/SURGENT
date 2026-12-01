"""Question-by-question comparison of two runs of one model on the 200-question subset, by question type.

  python tools/final_cvpr/paired_compare.py --model gpt-6-astra                      # end-to-end agent vs video-only baseline
  python tools/final_cvpr/paired_compare.py --model claude-opus-5.5 --b baseline_blind

Reads the end-to-end run (outputs/final_run/<model>/end200 or /end) and the baseline answers (<model>/baseline_<video|blind>.jsonl), scores the
final answer of every question with the same scorer as the benchmark (GTABenchEvaluator.answer_score), and prints, per question type and
per timeline kind: both right / only the agent right / only the baseline right / both wrong.  Scores are cached in
outputs/final_run/<model>/paired_scores.json so a rerun is instant.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, '.')
ROOT = 'outputs/final_run'


def first_user(it):
    return next(m['content'] for m in it['dialogs'] if m['role'] == 'user')


def final_answer(rec):
    p = rec['prediction']
    p = p[0] if p and isinstance(p[0], list) else p
    for m in reversed(p):
        if m['role'] == 'assistant' and not m.get('error') and (m.get('content') or '').strip() and not m.get('tool_calls'):
            return m['content']
    return ''


def n_calls(rec):
    p = rec['prediction']
    p = p[0] if p and isinstance(p[0], list) else p
    return sum(1 for m in p if m['role'] == 'assistant' and m.get('tool_calls') and m['tool_calls'][0]['function']['name'] != 'NoAction')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--b', default='baseline_video', help='the baseline answers file (without .jsonl) in the model folder')
    args = ap.parse_args()
    from opencompass.datasets.gta_bench import GTABenchEvaluator
    d = json.load(open('data/Final_CVPR_clean/all/dataset_subset200.json'))
    keys = list(d)
    runs = sorted(glob.glob(f'{ROOT}/{args.model}/end200/*/') or glob.glob(f'{ROOT}/{args.model}/end/*/'), key=os.path.getmtime)
    recs = []
    for f in sorted(glob.glob(runs[-1] + 'predictions/*/final_subset200_end_*.json'), key=lambda p: int(re.search(r'_(\d+)\.json$', p).group(1))):
        x = json.load(open(f))
        recs += [x[k] for k in sorted(x, key=int)]
    assert len(recs) == 200, len(recs)
    ev = GTABenchEvaluator(mode='every', subjective='nli')
    cache_f = f'{ROOT}/{args.model}/paired_scores.json'
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}

    def sc(tag, k, ans):
        key = f'{tag}|{k}|{hash(ans) & 0xffffffff}'
        if key not in cache:
            it = d[k]
            cache[key] = 0.0 if not ans else ev.answer_score(ans, it['gt_answer'], first_user(it))[0]
        return cache[key]
    agent = {k: sc('agent', k, final_answer(r)) for r, k in zip(recs, keys)}
    calls = {k: n_calls(r) for r, k in zip(recs, keys)}
    base = {}
    for l in open(f'{ROOT}/{args.model}/{args.b}.jsonl'):
        r = json.loads(l)
        base[r['key']] = sc(args.b, r['key'], r['answer'])
    json.dump(cache, open(cache_f, 'w'))
    assert set(base) == set(keys), 'the baseline has not answered all 200 questions yet'

    def kind(k):
        g = d[k]['gt_answer']
        return 'open' if isinstance(g, list) else 'objective' if 'whitelist' in g else 'timeline' if 'kind' in g else 'comment'
    groups = collections.defaultdict(list)
    for k in keys:
        groups['ALL'].append(k)
        groups[kind(k)].append(k)
        if kind(k) == 'timeline':
            groups['  timeline: ' + d[k]['gt_answer']['kind']].append(k)
    print(f'{args.model}: end-to-end agent vs {args.b}   (same 200 questions; right = score >= 0.5)\n')
    print(f"{'type':26}{'n':>4}{'agent':>7}{'base':>6}   {'both right':>10}{'agent only':>11}{'base only':>10}{'both wrong':>11}   {'same answer':>11}")
    order = ['ALL', 'objective', 'open', 'timeline'] + sorted(g for g in groups if g.startswith('  timeline')) + ['comment']
    for g in order:
        ks = groups[g]
        a = sum(agent[k] >= .5 for k in ks); b = sum(base[k] >= .5 for k in ks)
        both = sum(agent[k] >= .5 and base[k] >= .5 for k in ks)
        ao = sum(agent[k] >= .5 and base[k] < .5 for k in ks)
        bo = sum(agent[k] < .5 and base[k] >= .5 for k in ks)
        nb = sum(agent[k] < .5 and base[k] < .5 for k in ks)
        print(f"{g:26}{len(ks):4}{a:7}{b:6}   {both:10}{ao:11}{bo:10}{nb:11}   {100 * (both + nb) / len(ks):10.0f}%")
    print('\nagent tool use vs outcome (same questions): ')
    for lab, ks in (('no tool call', [k for k in keys if calls[k] == 0]), ('1+ tool calls', [k for k in keys if calls[k] > 0])):
        if ks:
            print(f"  {lab:14} n={len(ks):3}  agent right {sum(agent[k] >= .5 for k in ks):3}  baseline right {sum(base[k] >= .5 for k in ks):3}  (agent {100 * sum(agent[k] >= .5 for k in ks) / len(ks):.0f}% vs baseline {100 * sum(base[k] >= .5 for k in ks) / len(ks):.0f}%)")
    print(f"\nre-scored totals here: agent {100 * sum(agent.values()) / 200:.1f}%, {args.b} {100 * sum(base.values()) / 200:.1f}%")


if __name__ == '__main__':
    main()
