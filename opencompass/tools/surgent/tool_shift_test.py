"""Standalone tool reliability with shifted windows (Table: standalone tool reliability; run from opencompass/).

  python tools/surgent/tool_shift_test.py --prep             # writes outputs/surgent_runs/_toolshift/jobs.jsonl
  (agentlego env)  python ../agentlego/run_tool_jobs.py outputs/surgent_runs/_toolshift/jobs.jsonl outputs/surgent_runs/_toolshift/outputs.jsonl
  python tools/surgent/tool_shift_test.py --score            # writes outputs/surgent_runs/_toolshift/RESULTS.txt

Windows: the verified windows, i.e. the (start_time, end_time) of the tool calls in the clinician-reviewed reference
trajectories, on Cataract-1K videos with step annotations. Each call is run as is (shift 0) and with the window moved by
-10, -5, +5 and +10 s (same length, clipped to the video). Scored against the step annotations, as in tool_reliability.py:
  PhaseRecognition   frame accuracy (each second of the window: tool label == annotated phase)
  TemporalGrounding  R@1 at IoU >= 0.5 (the first returned span vs the annotated step inside the window), for queries naming a step
  EventDetection     recall in window (step seconds returned / step seconds in the window), for queries naming a step
"""
import argparse
import collections
import json
import os
import random
import re
import sys
from pathlib import Path

D = Path('outputs/surgent_runs/_toolshift')
SHIFTS = [0, -5, 5, -10, 10]
N_PER_TOOL = {'PhaseRecognition': 100, 'TemporalGrounding': 100, 'EventDetection': 100}

# reuse the ground truth and the helpers of tool_reliability.py (everything before its report)
_src = open('tools/surgent/tool_reliability.py').read()
exec(compile(_src[:_src.index("BAR = '='")], 'tool_reliability.py', 'exec'))


def prep():
    rng = random.Random(0)
    pools = collections.defaultdict(list)
    for src, c in ALL:  # noqa: F821
        if src != 'gold' or c['name'] not in N_PER_TOOL:
            continue
        a = c['args']
        case = case_of(a.get('video'))  # noqa: F821
        if not usable(case) or a.get('start_time') is None or a.get('end_time') is None:  # noqa: F821
            continue
        lo, hi = float(a['start_time']), float(a['end_time'])
        if hi - lo < 4:
            continue
        if c['name'] != 'PhaseRecognition':
            q = str(a.get('query') or a.get('event') or '').lower()
            st = next((s for pat, s in QUERY_STEP if re.search(pat, q)), None)  # noqa: F821
            if not st or not step_seconds(case, st, lo, hi):  # noqa: F821
                continue
        pools[c['name']].append(a)
    D.mkdir(parents=True, exist_ok=True)
    jobs = []
    for tool, n in N_PER_TOOL.items():
        pool = pools[tool]
        rng.shuffle(pool)
        for i, a in enumerate(pool[:n]):
            dur = DUR.get(case_of(a['video']))  # noqa: F821
            for s in SHIFTS:
                lo, hi = float(a['start_time']) + s, float(a['end_time']) + s
                if lo < 0 or (dur and hi > dur):        # keep the same window length: skip shifts that leave the video
                    continue
                args = dict(a, start_time=round(lo, 1), end_time=round(hi, 1))
                args.pop('context', None)
                jobs.append(dict(id=f'{tool}_{i}_{s:+d}', tool=tool, item=i, shift=s, args=args))
        print(tool, 'pool', len(pool), 'used', min(n, len(pool)))
    with open(D / 'jobs.jsonl', 'w') as f:
        for j in jobs:
            f.write(json.dumps(j) + '\n')
    print(len(jobs), 'jobs ->', D / 'jobs.jsonl')


def score():
    out = [json.loads(l) for l in open(D / 'outputs.jsonl')]
    acc = collections.defaultdict(lambda: [0, 0])         # (tool, shift) -> [right, total]
    errors = collections.Counter()
    for r in out:
        if r.get('error'):
            errors[r['tool']] += 1
            continue
        a, o = r['args'], r['output']
        case = case_of(a['video'])  # noqa: F821
        w = window_from_header(o) or (float(a['start_time']), float(a['end_time']))  # noqa: F821
        k = (r['tool'], abs(r['shift']))
        if r['tool'] == 'PhaseRecognition':
            segs = [(PRED_ALIAS.get(m.group(1).strip(), m.group(1).strip()), float(m.group(2)), float(m.group(3)))  # noqa: F821
                    for m in re.finditer(r'^- (.+?): ' + SPAN, o, re.M)]  # noqa: F821
            for t in range(int(w[0]) + 1, int(w[1])):
                g = gt_step_at(case, t)  # noqa: F821
                if g is None:
                    continue
                p = next((lab for lab, lo, hi in segs if lo <= t <= hi), 'Unknown')
                acc[k][0] += p == g
                acc[k][1] += 1
            continue
        q = str(a.get('query') or a.get('event') or '').lower()
        st = next((s for pat, s in QUERY_STEP if re.search(pat, q)), None)  # noqa: F821
        g = step_seconds(case, st, w[0], w[1])  # noqa: F821
        if not g:
            continue
        found = 'not found' not in o and 'not detected' not in o
        spans = [(float(x), float(y)) for x, y in re.findall(SPAN, o.split('occurs at:')[-1].split('detected at:')[-1])] if found else []  # noqa: F821
        if r['tool'] == 'TemporalGrounding':
            first = {t for t in range(int(spans[0][0]), int(spans[0][1]) + 1) if w[0] <= t <= w[1]} if spans else set()
            acc[k][0] += bool(first) and len(first & g) / len(first | g) >= 0.5
            acc[k][1] += 1
        else:
            pred = {t for x, y in spans for t in range(int(x), int(y) + 1) if w[0] <= t <= w[1]}
            acc[k][0] += len(pred & g) / len(g)
            acc[k][1] += 1
    lines = ['Standalone tool reliability, verified windows shifted (tools/surgent/tool_shift_test.py)', '',
             f"{'tool':20}{'metric':28}{'shift 0':>10}{'+-5 s':>10}{'+-10 s':>10}   n (0 / 5 / 10)"]
    metric = {'PhaseRecognition': 'frame accuracy (seconds)', 'TemporalGrounding': 'R@1, IoU >= 0.5', 'EventDetection': 'recall in window'}
    for tool in N_PER_TOOL:
        v = [acc[(tool, s)] for s in (0, 5, 10)]
        cells = ''.join(f'{100 * a / n:10.1f}' if n else f"{'-':>10}" for a, n in v)
        lines.append(f'{tool:20}{metric[tool]:28}{cells}   {" / ".join(str(n) for _, n in v)}')
    lines.append(f'\nfailed tool calls: {dict(errors)}')
    (D / 'RESULTS.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', action='store_true')
    ap.add_argument('--score', action='store_true')
    a = ap.parse_args()
    prep() if a.prep else score()
