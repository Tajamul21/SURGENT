"""Write a fixed subset of data/Final_CVPR_clean/all that represents the whole dataset (run from opencompass/).

Used for the closed API model (GPT-6 Astra), whose full run costs too much. The open models are scored on the same
questions from their existing full-run predictions, so the comparison is on identical questions.

Selection: stratified by set x answer type (rhexis objective / subjective, timeline kind, comment, gpt_generated
list / whitelist); each stratum gets its share of --n by largest remainder (at least 1 when the stratum exists), drawn
with a fixed seed. The subset keeps the row order of all/dataset.json (already shuffled), so it has the same mix.

  python tools/final_cvpr/make_subset.py [--n 200] [--seed 0]
Writes  all/dataset_subset<n>.json  (same item format; media paths unchanged, so it lives in all/) and
        all/subset<n>_keys.json     (the keys, in row order) and prints the subset vs full statistics.
"""
import argparse
import collections
import json
import random
from pathlib import Path

ALL = Path('data/Final_CVPR_clean/all')


def stratum(v):
    g = v['gt_answer']
    if isinstance(g, list):
        kind = 'open'
    elif 'whitelist' in g:
        kind = 'yesno'
    elif 'kind' in g:
        kind = 'timeline_' + g['kind']
    elif 'rules' in g:
        kind = 'comment'
    else:
        kind = 'other'
    return f"{v['set']}/{kind}"


def stats(items):
    n = len(items)
    steps = [sum(1 for d in v['dialogs'] if d['role'] == 'assistant' and 'tool_calls' in d) for v in items]
    tools = collections.Counter(d['tool_calls'][0]['function']['name'] for v in items for d in v['dialogs']
                                if d['role'] == 'assistant' and 'tool_calls' in d)
    tot = sum(tools.values())
    return dict(n=n, by_set={k: round(c / n * 100, 1) for k, c in sorted(collections.Counter(v['set'] for v in items).items())},
                mean_tool_calls=round(sum(steps) / n, 2),
                tool_share={k: round(c / tot * 100, 1) for k, c in tools.most_common()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    data = json.loads((ALL / 'dataset.json').read_text())
    groups = collections.defaultdict(list)
    for k, v in data.items():
        groups[stratum(v)].append(k)
    total = len(data)
    quota = {s: max(1, int(len(ks) * args.n / total)) for s, ks in groups.items()}
    rem = sorted(groups, key=lambda s: -(len(groups[s]) * args.n / total - int(len(groups[s]) * args.n / total)))
    i = 0
    while sum(quota.values()) < args.n:
        quota[rem[i % len(rem)]] += 1
        i += 1
    assert sum(quota.values()) == args.n, quota
    rng = random.Random(args.seed)
    chosen = set()
    for s in sorted(groups):
        chosen |= set(rng.sample(sorted(groups[s], key=int), quota[s]))
    keys = [k for k in data if k in chosen]   # row order of the full (shuffled) dataset

    sub = {k: data[k] for k in keys}
    (ALL / f'dataset_subset{args.n}.json').write_text(json.dumps(sub, indent=2, ensure_ascii=False))
    (ALL / f'subset{args.n}_keys.json').write_text(json.dumps(keys))
    print('stratum                      full  subset')
    for s in sorted(groups):
        print(f'  {s:<26} {len(groups[s]):>5}  {quota[s]:>5}')
    full, part = stats(list(data.values())), stats(list(sub.values()))
    print('full  ', json.dumps({k: full[k] for k in ('n', 'by_set', 'mean_tool_calls')}))
    print('subset', json.dumps({k: part[k] for k in ('n', 'by_set', 'mean_tool_calls')}))
    print('tool share % (full -> subset):')
    for t, p in full['tool_share'].items():
        print(f'  {t:<28} {p:>5} -> {part["tool_share"].get(t, 0):>5}')
    print('wrote', ALL / f'dataset_subset{args.n}.json')


if __name__ == '__main__':
    main()
