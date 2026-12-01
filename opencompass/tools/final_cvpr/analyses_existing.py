"""Every analysis that can be done from the EXISTING final-run predictions (no new agent runs).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 python tools/final_cvpr/analyses_existing.py

Needs outputs/final_run/_analysis/per_question.jsonl (tools/final_cvpr/per_question_scores.py).
Writes outputs/final_run/ANALYSES_EXISTING.txt (all tables, the rule behind each number, and the claims).
The GPU is only used by the NLI scorer for the prior (no-video) baseline of the open questions.
"""
import collections
import csv
import glob
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, 'tools/final_cvpr')
sys.path.insert(0, '.')
import make_report as MR  # noqa: E402

RUN = Path('outputs/final_run')
DATA = Path('data/Final_CVPR_clean/all')
OUTF = RUN / os.environ.get('OUT_FILE', 'ANALYSES_EXISTING.txt')
PQ_FILE = RUN / '_analysis' / os.environ.get('PQ_FILE', 'per_question.jsonl')
PQ_CHECK = RUN / '_analysis' / os.environ.get('PQ_CHECK', 'per_question_check.tsv')
RESULTS_CSV = RUN / os.environ.get('RESULTS_CSV', 'results_all.csv')
QWEN_1FPS = os.environ.get('QWEN_1FPS', '1') == '1'     # the old Qwen3.5-9B run was at 1 fps (frames always cover the window)
API = ['claude-opus-5.5', 'gemini-3.1-pro', 'gpt-6-astra']
MEDICAL = ['healthgpt-pro-27b', 'lingshu-32b', 'lingshu-7b', 'medgemma-27b-it']
TEMPORAL = {'TemporalGrounding', 'EventDetection', 'PhaseRecognition', 'KeyFrame', 'VideoClip'}
NAMES = {'claude-opus-5.5': 'Claude-Opus-5.5*', 'gemini-3.1-pro': 'Gemini-3.1-Pro*', 'gpt-6-astra': 'GPT-6-Astra*',
         'gemma-4-31b-it': 'Gemma-4-31B', 'gemma-4-e4b-it': 'Gemma-4-E4B', 'glm-4.6v-flash': 'GLM-4.6V-Flash',
         'healthgpt-pro-27b': 'HealthGPT-Pro-27B', 'internvl3.5-38b': 'InternVL3.5-38B', 'internvl3.5-8b': 'InternVL3.5-8B',
         'lingshu-32b': 'Lingshu-32B', 'lingshu-7b': 'Lingshu-7B', 'llama-4-scout-w4a16': 'Llama-4-Scout',
         'medgemma-27b-it': 'MedGemma-27B', 'minicpm-v-4.5': 'MiniCPM-V-4.5', 'mistral-small-3.2-24b': 'Mistral-Small-3.2',
         'molmo2-8b': 'Molmo2-8B', 'qwen3.5-9b': 'Qwen3.5-9B', 'qwen3.8-27b': 'Qwen3.8-27B'}
L = []
P = L.append
BAR = '=' * 118


def nm(m):
    return NAMES.get(m, m)


def table(h, rows):
    return MR.table(h, rows)


def f1(x, nd=1):
    return '-' if x is None else f'{x:.{nd}f}'


def pct(a, b, nd=1):
    return '-' if not b else f'{100 * a / b:.{nd}f}'


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def section(t):
    P(f'\n{BAR}\n{t}\n{BAR}')


# ------------------------------------------------------------------------------------------------ data
DS = json.loads((DATA / 'dataset.json').read_text())
SUB = set(map(str, json.loads((DATA / 'subset200_keys.json').read_text())))
ROWS = [json.loads(l) for l in open(PQ_FILE)]
BY = collections.defaultdict(dict)          # (model, mode) -> key -> row
for r in ROWS:
    BY[(r['model'], r['mode'])][r['key']] = r
MODELS = sorted({m for m, _ in BY}, key=lambda m: (m in API, m in MEDICAL, m))
SUMMARY = {r['model']: r for r in csv.DictReader(open(RESULTS_CSV))}


def judge(model):
    pat = 'reasoning_direct_subset200' if model in API else 'reasoning_direct'
    f = glob.glob(str(RUN / model / pat / '*' / 'scores.csv'))
    if not f:
        return {}
    out = {}
    for r in csv.DictReader(open(f[0])):
        out[r['key']] = {k: (float(v) if v not in ('', None) else None) for k, v in r.items() if k != 'key'}
    return out


JUDGE = {m: judge(m) for m in MODELS}

NUM = r'-?\d+(?:\.\d+)?'


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        m = re.search(NUM, str(v or ''))
        return float(m.group()) if m else None


def video_of(it):
    return next((f['path'] for f in it['files'] if f['type'] == 'video'), '')


def duration(key, it):
    for m in it['dialogs']:
        if m['role'] == 'tool':
            mm = re.search(r'Video duration: ([\d.]+)s', json.dumps(m['content']))
            if mm:
                return float(mm.group(1))
    v = DATA / video_of(it)
    try:
        return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of',
                                               'csv=p=0', str(v)], timeout=60))
    except Exception:
        return None


def frame_time(path):
    b = os.path.basename(str(path))
    m = re.match(r'frame_(\d+)\.jpg$', b)
    if m:
        return float(m.group(1))          # frames_1fps: frame index = second
    m = re.match(r't_(\d+(?:\.\d+)?)\.jpg$', b)
    if m:
        return float(m.group(1))          # traj_frames / KeyFrame: t_<seconds>
    return None


def call_window(args, dur):
    """(start, end) a call looks at, or None if it cannot be placed in time."""
    if not isinstance(args, dict):
        try:
            args = json.loads(args)
        except Exception:
            return None
    s, e = as_float(args.get('start_time')), as_float(args.get('end_time'))
    if 'video' in args:
        if s is None and e is None and args.get('time') is None:
            return (0.0, dur or 0.0)
        if args.get('time') is not None and s is None:
            t = as_float(args.get('time'))
            return None if t is None else (t - 1, t + 1)
        return (s if s is not None else 0.0, e if e is not None else (dur or 0.0))
    for k in ('image', 'frame'):
        if k in args:
            t = frame_time(args[k])
            return None if t is None else (t - 1, t + 1)
    return None


def gold_calls(it):
    return [m['tool_calls'][0]['function'] for m in it['dialogs'] if m.get('tool_calls')]


META = {}
for key, it in DS.items():
    dur = duration(key, it)
    wins = [w for f in gold_calls(it) if (w := call_window(f['arguments'], dur))]
    ev = min(wins, key=lambda w: w[1] - w[0]) if wins else None      # evidence window = the narrowest gold window
    META[key] = dict(set=it.get('set'), dur=dur, clip=video_of(it).startswith('clips/'), ev=ev,
                     gold_tools={f['name'] for f in gold_calls(it)}, q=it['dialogs'][0]['content'], gt=it['gt_answer'])


def overlap(a, b):
    return a and b and min(a[1], b[1]) - max(a[0], b[0]) >= 0


def localized(w, dur):
    return w and dur and (w[1] - w[0]) <= max(60.0, 0.25 * dur)


def ok_call(c):
    return not c['failed'] and c['name'] != 'NoAction' and bool((c.get('out') or '').strip())


def got_evidence(row, strict=True):
    """A successful call that looked at the verified evidence window (strict: a localized window, not the whole video)."""
    m = META[row['key']]
    for c in row.get('calls', []):
        if not ok_call(c):
            continue
        w = call_window(c['args'], m['dur'])
        if overlap(w, m['ev']) and (not strict or localized(w, m['dur'])):
            return True
    return False


def frames_cover(key, n=32):
    """Approx.: does one of n uniform input frames fall inside the evidence window?"""
    m = META[key]
    if not m['ev'] or not m['dur']:
        return False
    s, e = m['ev']
    step = m['dur'] / n
    return any(s <= (i + 0.5) * step <= e for i in range(n)) or (e - s) >= step


def ans(model, mode, keys=None):
    d = BY.get((model, mode), {})
    ks = [k for k in d if keys is None or k in keys]
    return (100 * sum(d[k]['score'] for k in ks) / len(ks), len(ks)) if ks else (None, 0)


def succ_calls(row):
    return sum(ok_call(c) for c in row.get('calls', []))


def all_calls(row):
    return sum(c['name'] != 'NoAction' for c in row.get('calls', []))


# ================================================================================================ 0. header
P(BAR)
P('ANALYSES FROM THE EXISTING FINAL-RUN PREDICTIONS (no new agent runs)          tools/final_cvpr/analyses_existing.py')
P(BAR)
P('Inputs: per-question re-scores of every official run (outputs/final_run/_analysis/per_question.jsonl, made by\n'
  'tools/final_cvpr/per_question_scores.py with the evaluator\'s own answer_score: regex / NLI / phase rules), the dataset\n'
  '(data/Final_CVPR_clean/all, 1,905 q; API models on the frozen 200-question subset), the judge scores per question\n'
  '(<model>/reasoning_direct*/.../scores.csv) and results_all.csv.  * = API model, 200-question subset.\n'
  'Re-score check: the recomputed Ans / Summ of every run equals its summary csv (table in _analysis/per_question_check.tsv).')
chk = list(csv.DictReader(open(PQ_CHECK), delimiter='\t'))
bad = [c for c in chk if abs(float(c['recomputed_acc']) - float(c['summary_acc'])) > 0.01]
P(f'  runs re-scored: {len(chk)};  runs whose recomputed accuracy differs from the summary by > 0.01: {len(bad)} '
  + (str([(c["model"], c["mode"], c["recomputed_acc"], c["summary_acc"]) for c in bad]) if bad else '(none)'))

# ================================================================================================ 1. checks
section('1. CHECKS ASKED FOR BEFORE THE ANALYSES')
P('1a. Do end-to-end agents see all 20 tools?')
lines = []
for m in MODELS:
    d = BY.get((m, 'end'))
    if not d:
        continue
    tot = out = 0
    names = set()
    for k, r in d.items():
        for c in r['calls']:
            if c['name'] == 'NoAction':
                continue
            tot += 1
            out += c['name'] not in META[k]['gold_tools']
            names.add(c['name'])
    lines.append([nm(m), tot, pct(out, tot), len(names)])
P(table(['model', 'end calls', '% outside the sample\'s gold tools', 'distinct tools called'], lines))
P('  YES for end-to-end: the saved run configs have all_tools=True and every model calls tools outside each sample\'s\n'
  '  gold toolset. Step-by-step uses the sample\'s own 3-5 tools (as GTA), so "choose among the 20 tools" is true only for\n'
  '  end-to-end; the Fig. 2 caption / Sec. 3 must say step-by-step offers the sample\'s own toolset.')

P('\n1b. Are Summ. and Ans. scored by the same answer scorer?')
P('  YES in code: both call GTABenchEvaluator.answer_score (objective regex, open NLI, timeline / comment rules).\n'
  '  The only difference is where the answer comes from: Summ. = the answer step after the gold history (step-by-step),\n'
  '  Ans. = the last message of the agent\'s own run. Answer produced at the answer step (step-by-step):')
lines = []
for m in MODELS:
    d = BY.get((m, 'step'))
    if not d:
        continue
    n = len(d)
    answered = sum(1 for r in d.values() if any(s['gold'] == 'answer' and s['pred'] == 'answer' for s in r['steps']))
    tool_instead = sum(1 for r in d.values() if any(s['gold'] == 'answer' and s['pred'] not in ('answer',) for s in r['steps']))
    e = BY.get((m, 'end'), {})
    e_ans = sum(1 for r in e.values() if r['answer'].strip()) if e else None
    lines.append([nm(m), n, pct(answered, n), pct(tool_instead, n), f1(ans(m, 'step')[0]),
                  pct(e_ans, len(e)) if e else '-', f1(ans(m, 'end')[0]), f1((ans(m, 'step')[0] or 0) - (ans(m, 'end')[0] or 0)) if e else '-'])
P(table(['model', 'n', 'step: % answered', 'step: % tool call / error at the answer step', 'Summ', 'end: % answered', 'Ans', 'Summ-Ans'], lines))
a = BY[('gpt-6-astra', 'step')]
both = [k for k in a if k in BY[('gpt-6-astra', 'end')]]
s_ok = sum(a[k]['score'] for k in both)
e_ok = sum(BY[('gpt-6-astra', 'end')][k]['score'] for k in both)
only_s = sum(1 for k in both if a[k]['score'] > BY[('gpt-6-astra', 'end')][k]['score'])
only_e = sum(1 for k in both if a[k]['score'] < BY[('gpt-6-astra', 'end')][k]['score'])
P(f'  GPT-6 Astra: Summ {100 * s_ok / len(both):.1f} vs Ans {100 * e_ok / len(both):.1f} on the same 200 q; right only with gold\n'
  f'  evidence {only_s}, right only end-to-end {only_e}. Its small gain is not a scorer difference: see the "% answered"\n'
  '  column - with the gold history it often emits another tool call (or a malformed step) instead of the answer.')

P('\n1c. All models on the same 200 questions (open models filtered from their full runs)')
lines = []
for m in MODELS:
    s, ns = ans(m, 'step', SUB)
    e, ne = ans(m, 'end', SUB)
    fs, _ = ans(m, 'step')
    fe, _ = ans(m, 'end')
    lines.append([nm(m), f1(e), f1(fe) if m not in API else '-', f1(s), f1(fs) if m not in API else '-', ne or ns])
P(table(['model', 'Ans (200)', 'Ans (1,905)', 'Summ (200)', 'Summ (1,905)', 'n'], lines))
P('  The 200-question numbers of the open models are within a few points of their 1,905-question numbers, so the subset\n'
  '  is representative and the API models can be compared with the open ones on it.')

# ------------------------------------------------------------------------------------------- 1d prior baseline
P('\n1d. Prior baseline (answers from the question statistics only, no video, no model)')
from opencompass.datasets.gta_bench import GTABenchEvaluator  # noqa: E402
EV = GTABenchEvaluator(mode='every', subjective='nli')


def loo_mode(vals, i):
    c = collections.Counter(v for j, v in enumerate(vals) if j != i)
    return c.most_common(1)[0][0] if c else None


def loo_median(vals, i):
    xs = [v for j, v in enumerate(vals) if j != i and v is not None]
    return statistics.median(xs) if xs else None


def prior_answers(keys):
    """One no-video answer per question, picked leave-one-out from the OTHER questions of the same type."""
    out = {}
    groups = collections.defaultdict(list)
    for k in keys:
        g = META[k]['gt']
        kind = EV.answer_kind(g)
        sub = g['kind'] if kind == 'timeline' else ''
        unit = g.get('unit', '') if kind == 'timeline' else ''
        groups[(kind, sub, unit)].append(k)
    for (kind, sub, unit), ks in groups.items():
        gts = [META[k]['gt'] for k in ks]
        for i, k in enumerate(ks):
            g = gts[i]
            if kind == 'objective':
                out[k] = 'Yes' if loo_mode([('yes' if any('yes' == a.lower() for al in x['whitelist'] for a in al) else 'no') for x in gts], i) == 'yes' else 'No'
            elif kind == 'comment':
                out[k] = loo_mode([x['canonical'] for x in gts], i)
            elif kind == 'subjective':
                out[k] = loo_mode([x[0] for x in gts], i)
            elif sub == 'step':
                out[k] = loo_mode([x['answer'] for x in gts], i)
            elif sub == 'choice':
                out[k] = g['options'][0]                      # always the first option offered
            elif sub == 'count':
                out[k] = str(loo_mode([x['answer'] for x in gts], i))
            elif sub in ('number', 'time'):
                out[k] = f'{loo_median([x["answer"] for x in gts], i):.1f}'
            elif sub == 'interval':
                out[k] = f'{loo_median([x["answer"][0] for x in gts], i):.1f} to {loo_median([x["answer"][1] for x in gts], i):.1f}'
    return out


def prior_scores(keys):
    pa = prior_answers(keys)
    res = {}
    for k in keys:
        s, kind = EV.answer_score(pa[k], META[k]['gt'], META[k]['q'])
        res[k] = (float(s), kind, META[k]['gt']['kind'] if kind == 'timeline' else '')
    return res, pa


PRI, PRI_ANS = prior_scores(list(DS))
PRI200, _ = prior_scores([k for k in DS if k in SUB])
lines = []
for lab, keyset in (('all 1,905', PRI), ('subset 200', PRI200)):
    by = collections.defaultdict(lambda: [0, 0.0])
    for k, (s, kind, sub) in keyset.items():
        by[kind][0] += 1
        by[kind][1] += s
        if kind == 'timeline':
            by['tl:' + sub][0] += 1
            by['tl:' + sub][1] += s
    tot = sum(v[0] for v in keyset.values()) / len(keyset) * 100
    lines.append([lab, f1(tot)] + [f'{pct(by[c][1], by[c][0])} (n={by[c][0]})' for c in ('objective', 'subjective', 'timeline', 'comment')])
P(table(['questions', 'prior acc', 'objective', 'open', 'timeline', 'comment'], lines))
by = collections.defaultdict(lambda: [0, 0.0])
for k, (s, kind, sub) in PRI.items():
    if kind == 'timeline':
        by[sub][0] += 1
        by[sub][1] += s
P('  timeline by kind (1,905): ' + ', '.join(f'{s} {pct(v[1], v[0])}% (n={v[0]})' for s, v in sorted(by.items())))
P('  Rule: objective = the majority yes/no; comment = the most frequent canonical comment; open = the most frequent first\n'
  '  reference; timeline step / count = the most frequent gold; number / time / interval = the median gold; choice = the\n'
  '  first option. Every pick is leave-one-out (made from the OTHER questions of the same type), scored by the real scorer.')
prior_all = sum(v[0] for v in PRI.values()) / len(PRI) * 100
prior_200 = sum(v[0] for v in PRI200.values()) / len(PRI200) * 100
open_end = [ans(m, 'end')[0] for m in MODELS if m not in API and ans(m, 'end')[0] is not None]
below = [nm(m) for m in MODELS if m not in API and ans(m, 'end')[0] is not None and ans(m, 'end')[0] <= prior_all]
P(f'  => prior = {prior_all:.1f}% on 1,905 q ({prior_200:.1f}% on the 200). End-to-end Ans of the {len(open_end)} open / medical models:\n'
  f'     median {statistics.median(open_end):.1f}, range {min(open_end):.1f}-{max(open_end):.1f}; at or below the prior: {len(below)} ({", ".join(below) or "none"}).')
YN = re.compile(r'^(did|was|were|is|are|does|do|has|had|can|could)\b', re.I)
ok_open = [k for k in DS if PRI[k][1] == 'subjective']
yn = [k for k in ok_open if YN.search(META[k]['q'].strip())]
oth = [k for k in ok_open if k not in yn]
P(f'  Open-question prior answer = "{collections.Counter(PRI_ANS[k] for k in ok_open).most_common(1)[0][0]}" for almost every open question; the NLI scorer\n'
  f'  accepts it on {pct(sum(PRI[k][0] for k in yn), len(yn))}% of the {len(yn)} open questions phrased as yes/no ("Did / Was / Is ...")\n'
  f'  and on {pct(sum(PRI[k][0] for k in oth), len(oth))}% of the other {len(oth)}. => Many "open" rhexis questions are yes/no questions whose\n'
  '  references begin with "Yes"; a bare "Yes" is scored right. Either score these with the objective rule, or report the\n'
  '  open accuracy next to this prior.')
cm = [k for k in DS if META[k]['set'] == 'phase_comment']
top = collections.Counter(META[k]['gt']['canonical'] for k in cm).most_common(1)[0]
P(f'  Note: {top[1]} of {len(cm)} comment questions ({100 * top[1] / len(cm):.0f}%) share one answer ("{top[0]}"), so a constant\n'
  '  answer already gets about half of the comment set right; report comment accuracy next to this prior.')

# ================================================================================================ 2. evidence vs accuracy
section('2. ACCURACY DOES NOT TRACK EVIDENCE (end-to-end)')
lines, xs, ys = [], [], []
for m in MODELS:
    d = BY.get((m, 'end'))
    if not d:
        continue
    n = len(d)
    calls = sum(all_calls(r) for r in d.values())
    succ = sum(succ_calls(r) for r in d.values())
    zero = sum(1 for r in d.values() if succ_calls(r) == 0)
    a_, _ = ans(m, 'end')
    lines.append([nm(m), n, f1(a_), f'{calls / n:.2f}', f'{succ / n:.2f}', pct(calls - succ, calls), pct(zero, n)])
    if m not in API:
        xs.append(succ / n)
        ys.append(a_)
P(table(['model', 'n', 'Ans', 'calls/q', 'successful calls/q', '% calls failed', '% q with no successful call'], lines))
rho, p = stats.spearmanr(xs, ys)
RHO_CALLS = (rho, p, len(xs))
P(f'  Spearman rho(successful calls per question, Ans) over the {len(xs)} open / medical models = {rho:.2f} (p = {p:.2f}).')
P('  "successful" = not an error and a non-empty tool output (NoAction placeholders excluded).')

# within-model: correct rate with vs without any successful call
lines = []
for m in MODELS:
    d = BY.get((m, 'end'))
    if not d:
        continue
    w = [r for r in d.values() if succ_calls(r) > 0]
    wo = [r for r in d.values() if succ_calls(r) == 0]
    lines.append([nm(m), len(w), pct(sum(r['score'] for r in w), len(w)), len(wo), pct(sum(r['score'] for r in wo), len(wo))])
P('\n  Within each model: accuracy of episodes with at least one successful tool output vs none')
P(table(['model', 'n with', 'Ans with', 'n none', 'Ans none'], lines))

# rank correlations Arg / Tool vs Ans
P('\n  Rank agreement between process scores (step-by-step) and the end-to-end answer, Kendall tau:')
for lab, ms in (('all models with both modes', [m for m in MODELS if BY.get((m, 'end')) and m in SUMMARY]),
                ('open + medical only', [m for m in MODELS if BY.get((m, 'end')) and m in SUMMARY and m not in API])):
    for col in ('Arg', 'Tool', 'Inst', 'Summ'):
        x = [float(SUMMARY[m][col]) for m in ms]
        y = [float(SUMMARY[m]['Ans']) for m in ms]
        t, p = stats.kendalltau(x, y)
        P(f'    {lab:30s} {col:4s} vs Ans: tau = {t:.2f} (p = {p:.2f}, n = {len(ms)})')

# ================================================================================================ 3. grounded accuracy
section('3. GROUNDED ACCURACY: RIGHT ANSWER, WITH OR WITHOUT THE EVIDENCE (end-to-end)')
P('Evidence window of a question = the narrowest time window of its verified (gold) trajectory (time arguments, or a frame\n'
  '+-1 s). "Tool evidence" = a successful tool call whose window overlaps it and is localized (<= max(60 s, 25% of the video));\n'
  '"lenient" also counts whole-video calls. Clip questions (rhexis clips): the window rule is meaningless on a 30-60 s clip,\n'
  'so tool evidence = judge Evidence Grounding EG >= 0.5 (as proposed). "Frames cover" = one of the 32 uniform input frames\n'
  'falls in the window (approximation of the vLLM / API frame sampling; Qwen3.5-9B was at 1 fps, so always covered).')
lines = []
GA = {}
for m in MODELS:
    d = BY.get((m, 'end'))
    if not d:
        continue
    n = len(d)
    c_ev = c_noev_fr = c_noev = wrong = c_len = 0
    full_n = full_c = full_cev = 0
    for k, r in d.items():
        if r['score'] < 0.5:
            wrong += 1
            continue
        if META[k]['clip']:
            eg = (JUDGE[m].get(k) or {}).get('EG')
            ev = eg is not None and eg >= 0.5
        else:
            ev = got_evidence(r, strict=True)
            c_len += got_evidence(r, strict=False)
        if ev:
            c_ev += 1
        elif not META[k]['clip'] and ((m == 'qwen3.5-9b' and QWEN_1FPS) or frames_cover(k)):
            c_noev_fr += 1
        else:
            c_noev += 1
    for k, r in d.items():
        if not META[k]['clip']:
            full_n += 1
            full_c += r['score'] >= 0.5
            full_cev += r['score'] >= 0.5 and got_evidence(r)
    GA[m] = (c_ev, c_noev_fr, c_noev, wrong, n)
    lines.append([nm(m), n, pct(c_ev + c_noev_fr + c_noev, n), pct(c_ev, n), pct(c_noev_fr, n), pct(c_noev, n), pct(wrong, n),
                  pct(c_ev, c_ev + c_noev_fr + c_noev), pct(full_cev, full_c)])
P(table(['model', 'n', 'Ans', 'right+tool evidence', 'right, no tool ev., frames cover', 'right, no evidence', 'wrong',
         '% of right answers grounded', 'full videos: % right grounded'], lines))
P('  (all columns are % of the n questions except the last two, which are % of the right answers)')
tot_r = sum(v[0] + v[1] + v[2] for v in GA.values())
tot_g = sum(v[0] for v in GA.values())
P(f'  Pooled over models: {pct(tot_g, tot_r)}% of right answers came with tool evidence of the verified moment; the rest were\n'
  '  right without the agent ever obtaining it (from the attached frames, from priors, or by chance).')

# ================================================================================================ 4. chain break
section('4. WHERE THE CHAIN BREAKS (wrong end-to-end episodes, first matching reason)')
P('Order of the rules: (a) no tool call at all; (b) every call failed (invalid call / error); (c) no successful call used any\n'
  'tool of the verified trajectory (wrong tools); (d) full videos: no successful call looked at the evidence window\n'
  '(window misses the moment); (e) the evidence was obtained (or, clips, a gold tool succeeded) but the answer is wrong\n'
  '(misreading / reasoning).')
lines = []
CB = {}
for m in MODELS:
    d = BY.get((m, 'end'))
    if not d:
        continue
    c = collections.Counter()
    for k, r in d.items():
        if r['score'] >= 0.5:
            continue
        calls = [x for x in r['calls'] if x['name'] != 'NoAction']
        okc = [x for x in calls if ok_call(x)]
        if not calls:
            c['a no call'] += 1
        elif not okc:
            c['b all calls failed'] += 1
        elif not any(x['name'] in META[k]['gold_tools'] for x in okc):
            c['c wrong tools'] += 1
        elif not META[k]['clip'] and not got_evidence(r, strict=True):
            c['d missed the moment'] += 1
        else:
            c['e misread / reasoning'] += 1
    w = sum(c.values())
    CB[m] = c
    lines.append([nm(m), w] + [pct(c[x], w) for x in ('a no call', 'b all calls failed', 'c wrong tools', 'd missed the moment', 'e misread / reasoning')])
P(table(['model', 'wrong', '(a) no call', '(b) all failed', '(c) wrong tools', '(d) missed moment', '(e) misread'], lines))
op = collections.Counter()
for m, c in CB.items():
    if m not in API:
        op.update(c)
w = sum(op.values())
P(f'  Open + medical pooled: (a) {pct(op["a no call"], w)}  (b) {pct(op["b all calls failed"], w)}  (c) {pct(op["c wrong tools"], w)}  '
  f'(d) {pct(op["d missed the moment"], w)}  (e) {pct(op["e misread / reasoning"], w)} % of wrong episodes.')

P('\n  Error types of failed calls (end-to-end) and calls whose raw text contains a made-up tool result ("Response:" written\n'
  '  by the model itself after the call, which breaks the JSON):')
lines = []
for m in MODELS:
    d = BY.get((m, 'end'))
    if not d:
        continue
    et = collections.Counter()
    fab = fails = 0
    for r in d.values():
        for x in r['calls']:
            if x['failed'] and x['name'] != 'NoAction':
                fails += 1
                et[x['err'] or '?'] += 1
                fab += 'Response:' in (x.get('err_msg') or '')
    top = ', '.join(f'{k} {pct(v, fails, 0)}%' for k, v in et.most_common(3))
    lines.append([nm(m), fails, top, pct(fab, fails)])
P(table(['model', 'failed calls', 'top error types', '% with a self-written "Response:"'], lines))

# ================================================================================================ 5. long videos
section('5. LONG PROCEDURES AND SPARSE EVIDENCE (end-to-end; step-by-step Summ. for contrast)')
BINS = [(0, 5), (5, 10), (10, 15), (15, 1e9)]
blab = ['clip', '<5 min', '5-10', '10-15', '>=15']


def lbin(k):
    m = META[k]
    if m['clip']:
        return 'clip'
    d = (m['dur'] or 0) / 60
    for (a_, b_), lab in zip(BINS, blab[1:]):
        if a_ <= d < b_:
            return lab
    return '>=15'


ESH = [(0, 2), (2, 5), (5, 10), (10, 25), (25, 101)]
elab = ['<2%', '2-5%', '5-10%', '10-25%', '>=25%']


def ebin(k):
    m = META[k]
    if m['clip'] or not m['ev'] or not m['dur']:
        return None
    s = 100 * (m['ev'][1] - m['ev'][0]) / m['dur']
    for (a_, b_), lab in zip(ESH, elab):
        if a_ <= s < b_:
            return lab
    return '>=25%'


cnt = collections.Counter(lbin(k) for k in DS)
durs = [META[k]['dur'] for k in DS if not META[k]['clip'] and META[k]['dur']]
P(f'Full videos: {len(durs)} q, {min(durs) / 60:.1f}-{max(durs) / 60:.1f} min (median {statistics.median(durs) / 60:.1f}); clips: {cnt["clip"]} q.')
P('Questions per bin: ' + ', '.join(f'{b} {cnt[b]}' for b in blab))
for mode, lab in (('end', 'Ans (end-to-end)'), ('step', 'Summ (step-by-step, gold evidence)')):
    lines = []
    for m in MODELS:
        d = BY.get((m, mode))
        if not d or m in API:
            continue
        g = collections.defaultdict(list)
        for k, r in d.items():
            g[lbin(k)].append(r['score'])
        lines.append([nm(m)] + [pct(sum(g[b]), len(g[b])) for b in blab])
    pooled = collections.defaultdict(list)
    for m in MODELS:
        if m in API:
            continue
        for k, r in BY.get((m, mode), {}).items():
            pooled[lbin(k)].append(r['score'])
    lines.append(['POOLED open+medical'] + [pct(sum(pooled[b]), len(pooled[b])) for b in blab])
    P(f'\n  {lab} by video length')
    P(table(['model'] + blab, lines))
xs, ys = [], []
for m in MODELS:
    if m in API:
        continue
    for k, r in BY.get((m, 'end'), {}).items():
        if not META[k]['clip'] and META[k]['dur']:
            xs.append(META[k]['dur'])
            ys.append(r['score'])
rho, p = stats.spearmanr(xs, ys)
P(f'  Pooled open+medical, full videos: Spearman rho(video length, correct) = {rho:.3f} (p = {p:.1e}, n = {len(xs)}).')
for mode, lab in (('end', 'Ans'), ('step', 'Summ')):
    pooled = collections.defaultdict(list)
    for m in MODELS:
        if m in API:
            continue
        for k, r in BY.get((m, mode), {}).items():
            b = ebin(k)
            if b:
                pooled[b].append(r['score'])
    P(f'  {lab} by evidence share (evidence window / video length), pooled open+medical: '
      + ', '.join(f'{b} {pct(sum(pooled[b]), len(pooled[b]))} (n={len(pooled[b])})' for b in elab))
P('  (the evidence-share bins are dominated by the timeline set; read with the per-set table in 7)')

# ================================================================================================ 6. complications
section('6. ADVERSE EVENTS vs ROUTINE EVENTS')
ADV = re.compile(r'ruptur|prolaps|bleed', re.I)
adv = [k for k in DS if META[k]['set'] != 'rhexis' and (ADV.search(META[k]['q']) or ADV.search(json.dumps(META[k]['gt'])))]
DIFF = re.compile(r'iris hook|malyugin|trypan|stitch', re.I)
diff = [k for k in DS if META[k]['set'] == 'phase_comment' and DIFF.search(json.dumps(META[k]['gt']))]
rout = [k for k in DS if META[k]['set'] in ('phase_comment', 'gpt_generated', 'phase_timeline') and k not in adv and k not in diff]
P(f'Adverse events (posterior capsule rupture, iris prolapse, bleeding; any set but rhexis): {len(adv)} q '
  f'({collections.Counter(META[k]["set"] for k in adv)}).')
P(f'Difficult-case management (iris hooks, Malyugin ring, trypan blue, ring stitch; comment set): {len(diff)} q.')
P(f'Routine events: every other phase_comment / phase_timeline / gpt_generated question ({len(rout)} q).')
P('  keys of the adverse-event questions: ' + ' '.join(sorted(adv, key=int)))
for mode, lab in (('end', 'Ans'), ('step', 'Summ')):
    lines = []
    pool = {'adv': [0, 0], 'diff': [0, 0], 'rout': [0, 0]}
    for m in MODELS:
        d = BY.get((m, mode))
        if not d:
            continue
        row = [nm(m)]
        for g, ks in (('adv', adv), ('diff', diff), ('rout', rout)):
            ks = [k for k in ks if k in d]
            s = sum(d[k]['score'] for k in ks)
            lo, hi = wilson(s, len(ks))
            row.append(f'{pct(s, len(ks))} [{f1(lo, 0)}-{f1(hi, 0)}] n={len(ks)}' if ks else '-')
            if m not in API:
                pool[g][0] += s
                pool[g][1] += len(ks)
        lines.append(row)
    row = ['POOLED open+medical']
    for g in ('adv', 'diff', 'rout'):
        lo, hi = wilson(*pool[g])
        row.append(f'{pct(*pool[g])} [{f1(lo, 0)}-{f1(hi, 0)}] n={pool[g][1]}')
    lines.append(row)
    P(f'\n  {lab}, % correct [95% Wilson CI]')
    P(table(['model', 'adverse events', 'difficult-case mgmt', 'routine events'], lines))
P('  Per adverse-event question, number of models right (end-to-end / step-by-step, open+medical):')
for k in sorted(adv, key=int):
    e = [BY[(m, 'end')][k]['score'] for m in MODELS if m not in API and k in BY.get((m, 'end'), {})]
    s = [BY[(m, 'step')][k]['score'] for m in MODELS if m not in API and k in BY.get((m, 'step'), {})]
    P(f'    {k:>5} {META[k]["set"]:14s} end {int(sum(e))}/{len(e)}  step {int(sum(s))}/{len(s)}  | {META[k]["q"][:90]}')

# ================================================================================================ 7. by set
section('7. STEP-BY-STEP vs END-TO-END BY QUESTION SOURCE (the gain from verified evidence)')
SETS = ['rhexis', 'phase_comment', 'phase_timeline', 'gpt_generated']
lines = []
for m in MODELS:
    row = [nm(m)]
    for st in SETS:
        ks = {k for k in DS if META[k]['set'] == st}
        e, _ = ans(m, 'end', ks)
        s, _ = ans(m, 'step', ks)
        row.append(f'{f1(e)} / {f1(s)}')
    lines.append(row)
P(table(['model (Ans / Summ)'] + SETS, lines))
P('  prior baseline per set: ' + ', '.join(
    f'{st} {pct(sum(PRI[k][0] for k in DS if META[k]["set"] == st), sum(1 for k in DS if META[k]["set"] == st))}' for st in SETS))

# ================================================================================================ 8. timeline tolerance
section('8. TEMPORAL TOLERANCE CURVE (timeline number / time / interval questions in seconds)')
TOLS = [1, 2, 5, 10, 20, 30, 60, 120]
tlk = [k for k in DS if META[k]['set'] == 'phase_timeline' and META[k]['gt']['kind'] in ('time', 'number', 'interval')
       and META[k]['gt'].get('unit', 's') in ('s', '', None)]
P(f'{len(tlk)} questions (kinds time / number in s / interval). Correct at tolerance t = |first number - gold| <= t\n'
  '(interval: both ends within t). The dataset tolerance is per question (4-5 s typical).')


def tl_ok(k, a, t):
    g = META[k]['gt']
    n = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', a or '')]
    if g['kind'] == 'interval':
        return len(n) >= 2 and abs(n[0] - g['answer'][0]) <= t and abs(n[1] - g['answer'][1]) <= t
    return bool(n) and abs(n[0] - g['answer']) <= t


for mode in ('end', 'step'):
    lines = []
    for m in MODELS:
        d = BY.get((m, mode))
        if not d:
            continue
        ks = [k for k in tlk if k in d]
        lines.append([nm(m), len(ks)] + [pct(sum(tl_ok(k, d[k]['answer'], t) for k in ks), len(ks)) for t in TOLS])
    ks = tlk
    lines.append(['prior (median)', len(ks)] + [pct(sum(tl_ok(k, PRI_ANS[k], t) for k in ks), len(ks)) for t in TOLS])
    P(f'\n  {mode}')
    P(table(['model', 'n'] + [f'<={t}s' for t in TOLS], lines))

# ================================================================================================ 9. medical
section('9. MEDICAL TUNING vs TOOL USE (existing runs only)')
lines = []
for m in MODELS:
    if m in API:
        continue
    d = BY.get((m, 'end'))
    if not d:
        continue
    calls = sum(all_calls(r) for r in d.values())
    succ = sum(succ_calls(r) for r in d.values())
    st = SUMMARY.get(m, {})
    lines.append([nm(m), 'medical' if m in MEDICAL else 'general', pct(calls - succ, calls), st.get('Inst'), st.get('Tool'), st.get('Arg'),
                  st.get('Summ'), st.get('Ans')])
P(table(['model', 'type', 'end % calls failed', 'Inst', 'Tool', 'Arg', 'Summ', 'Ans'], lines))
med = [r for r in lines if r[1] == 'medical']
gen = [r for r in lines if r[1] == 'general']
P(f'  median end-to-end call failure: medical {statistics.median(float(r[2]) for r in med):.1f}% vs general '
  f'{statistics.median(float(r[2]) for r in gen):.1f}%; median Summ medical {statistics.median(float(r[6]) for r in med):.1f} vs '
  f'general {statistics.median(float(r[6]) for r in gen):.1f}.')
P('  The matched base models were NOT run (Lingshu = Qwen2.5-VL, MedGemma = Gemma-3, HealthGPT = its own base), so this is a\n'
  '  correlation across model families, not a controlled test; the controlled version needs 2-3 base-model runs.')

# ================================================================================================ 10. efficiency
section('10. EFFICIENCY (end-to-end)')
lines = []
for m in MODELS:
    d = BY.get((m, 'end'))
    if not d:
        continue
    right = sum(r['score'] for r in d.values())
    calls = sum(all_calls(r) for r in d.values())
    succ = sum(succ_calls(r) for r in d.values())
    tok = ''
    sp = RUN / m / ('spend_end.jsonl' if m != 'gpt-6-astra' else 'spend_end_rest.jsonl')
    if m in API:
        files = [RUN / m / 'spend_end.jsonl'] if m != 'gpt-6-astra' else [RUN / m / 'spend_end_full.jsonl', RUN / m / 'spend_end_rest.jsonl']
        ti = to = 0
        for f in files:
            if f.exists():
                for l in open(f):
                    try:
                        j = json.loads(l)
                    except Exception:
                        continue
                    ti += j.get('in', 0)
                    to += j.get('out', 0)
        tok = f'{(ti + to) / max(right, 1) / 1000:.0f}k'
    lines.append([nm(m), int(right), f'{calls / max(right, 1):.1f}', f'{succ / max(right, 1):.1f}', tok or '-'])
P(table(['model', 'right answers', 'calls per right answer', 'successful calls per right answer', 'tokens per right answer (API)'], lines))
P('  GPT-6 Astra tokens include the stopped end_full run that was merged with end_rest; latency per question is not\n'
  '  comparable across runs (shared GPUs, rate limits, resumed runs), so it is not reported.')

# ================================================================================================ 11. clinician verification
section('11. WHAT CLINICIAN VERIFICATION CHANGED')
REV = {
    'the clinician 2026-11-01 (rhexis 1st round)': '../data_old/rhexis_trajectories/catagent_traj_review_clinician_2026-11-01-19-51.json',
    'the clinician 2026-11-09 (all sets, cumulative)': '../data_old/catagent_traj_review_clinician_2026-11-09-22-43.json',
    'iali12 2026-11-07 (cumulative)': '../data_old/catagent_review_iali12_2026-11-07-16-21.json'}
lines = []
QA_LINES = []
for lab, f in REV.items():
    f = Path(f)
    if not f.exists():
        f = Path('data_old') / f.name if (Path('data_old') / f.name).exists() else Path('data_old/rhexis_trajectories') / f.name
    if not f.exists():
        continue
    r = json.load(open(f))
    sm = r.get('samples', {})
    c = collections.Counter()
    ns = nflag = 0
    for s in sm.values():
        if not isinstance(s, dict):
            continue
        ns += 1
        any_bad = False
        for st in (s.get('steps') or {}).values():
            if isinstance(st, dict):
                for part in ('thought', 'call', 'output'):
                    v = (st.get(part) or {}).get('v') if isinstance(st.get(part), dict) else None
                    if v:
                        c[(part, v)] += 1
                        any_bad |= v in ('flag', 'wrong')
        any_bad |= bool((s.get('comment') or '').strip())
        nflag += any_bad
    if not c and any(isinstance(x, dict) and x.get('questions') for x in sm.values()):      # question-level QA review
        qc = collections.Counter(q.get('correctness') or 'unrated' for x in sm.values() if isinstance(x, dict)
                                 for q in (x.get('questions') or {}).values())
        qsel = sum(bool(q.get('selected')) for x in sm.values() if isinstance(x, dict) for q in (x.get('questions') or {}).values())
        QA_LINES.append(f'  {lab}: question-level QA review (not trajectories): {sum(qc.values())} candidate questions on {ns} videos, '
                        + ', '.join(f'{k} {v}' for k, v in qc.most_common()) + f'; {qsel} selected for the dataset.')
        continue
    rated = sum(v for (p_, _), v in c.items() if p_ == 'thought')
    lines.append([lab, ns, rated, c[('thought', 'ok')], c[('thought', 'flag')], c[('thought', 'wrong')], nflag])
P(table(['review export', 'samples', 'thoughts rated', 'ok', 'flag', 'wrong', 'samples with a flag / wrong / comment'], lines))
for x in QA_LINES:
    P(x)
P('  After the reviews: 19 rhexis trajectories regenerated with the notes (17 kept after re-check, 2 removed), 5 comment\n'
  '  questions removed after the clinician review, 5 more after the QA check, 3 final-batch questions never added.')
regen = ['17', '24', '38', '71', '152', '172', '194', '207', '211', '512', '663', '687', '699', '701', '738', '750', '784']
dd = Path('../data_old/rhexis_traj_review_batch_002/samples_open') if Path('../data_old').exists() else Path('data_old/rhexis_traj_review_batch_002/samples_open')
if not dd.exists():
    dd = Path('data_old/rhexis_traj_review_batch_002/samples_open')
draft = {k: json.load(open(dd / f'{k}.json'))[k] for k in regen if (dd / f'{k}.json').exists()}
chg = collections.Counter()
for k, dr in draft.items():
    vf = DS.get(k)
    if not vf:
        continue
    a_ = [c['name'] for c in gold_calls(dr)]
    b_ = [c['name'] for c in gold_calls(vf)]
    chg['tool sequence changed'] += a_ != b_
    chg['tool set changed'] += set(a_) != set(b_)
    chg['fewer calls'] += len(b_) < len(a_)
    chg['more calls'] += len(b_) > len(a_)
    aw = [call_window(c['arguments'], META[k]['dur']) for c in gold_calls(dr)]
    bw = [call_window(c['arguments'], META[k]['dur']) for c in gold_calls(vf)]
    chg['time windows changed'] += [w for w in aw if w] != [w for w in bw if w]
    chg['final answer sentence reworded (references unchanged)'] += dr['dialogs'][-1].get('content') != vf['dialogs'][-1].get('content')
    chg['references changed'] += dr['gt_answer'] != vf['gt_answer']
    reaches_end = lambda ws: any(w and META[k]['dur'] and w[1] >= META[k]['dur'] - 1.0 for w in ws)
    chg['draft windows reach the clip end'] += reaches_end(aw)
    chg['verified windows reach the clip end'] += reaches_end(bw)
P(f'  The {len(draft)} regenerated trajectories, draft (GPT, batch 002) vs verified: ' + '; '.join(f'{k} {v}' for k, v in chg.items()))
P('  Re-scoring models against the drafts is only possible on these 17 questions (no other drafts differ from the\n'
  '  verified trajectories), so tool-recall against draft vs verified is shown for completeness, not as a ranking result:')
lines = []
for m in MODELS:
    d = BY.get((m, 'end'), {})
    ks = [k for k in draft if k in d]
    if not ks:
        continue
    def recall(gold_of):
        hit = tot = 0
        for k in ks:
            used = {c['name'] for c in d[k]['calls'] if c['name'] != 'NoAction'}
            g = [c['name'] for c in gold_calls(gold_of(k))]
            tot += len(g)
            hit += sum(x in used for x in g)
        return 100 * hit / tot if tot else None
    lines.append([nm(m), len(ks), f1(recall(lambda k: draft[k])), f1(recall(lambda k: DS[k]))])
P(table(['model', 'n', 'tool recall vs draft', 'tool recall vs verified'], lines))

# ================================================================================================ 12. claims
section('12. CLAIMS THESE NUMBERS SUPPORT (fill-ins for the paper; check wording before use)')
P(f'C1  Prior: answering from question statistics alone gets {prior_all:.1f}% (1,905 q); {len(below)} of the {len(open_end)} open / medical agents\n'
  f'    are at or below it end-to-end (median agent {statistics.median(open_end):.1f}%). See 1d, 7.')
P(f'C2  Accuracy does not track evidence: Spearman rho(successful calls/q, Ans) = {RHO_CALLS[0]:.2f} (p = {RHO_CALLS[1]:.2f}, {RHO_CALLS[2]} open / medical models);\n'
  '    Kendall tau(Arg, Ans) in 2.')
P('C3  Grounding: share of right answers that came with tool evidence of the verified moment per model in 3.')
P('C4  Chain break: for open models the dominant failure is (b) every call failed - they cannot operate the tools - before\n'
  '    any question of finding the moment arises; for the API models it is (d)/(e). See 4.')
P('C5  With verified evidence (Summ.) nearly every model gains, most on timeline and comment; see 7.')
P('C6  Adverse events: see 6 (n is small: report the CIs).')
P('C7  Long videos / sparse evidence: see 5.')
P('Open items NOT doable from existing predictions: direct (no-tool) baseline, oracle ladder (evidence window / first k steps),\n'
  'base-model runs for the medical models, tool ablations, matched viewing budget, human baseline.')

OUTF.write_text('\n'.join(L) + '\n')
print('\n'.join(L))
print(f'\nwritten {OUTF}')
