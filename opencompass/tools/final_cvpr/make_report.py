"""Helpers that read OpenCompass run folders (predictions, summaries); used by the analysis scripts."""
import argparse
import collections
import csv
import datetime
import glob
import json
import os
import re
import statistics
from pathlib import Path

ROOT = Path('outputs/final_run')
DATA = Path('data/Final_CVPR_clean/all')
PRICES = {'gpt-6-astra': (10, 50), 'claude-opus-5.5': (4, 20), 'gemini-3.1-pro': (2, 12)}   # USD per MTok in / out


# ---------------------------------------------------------------- loading
def newest(globpat):
    xs = sorted(glob.glob(globpat), key=os.path.getmtime)
    return xs[-1] if xs else None


def summary_of(run):
    f = newest(os.path.join(run, 'summary', '*.csv'))
    if not f:
        return None
    out = {}
    for r in list(csv.reader(open(f)))[1:]:
        try:
            out[r[2]] = float(r[4])
        except (ValueError, IndexError):
            pass
    return out


def shard_no(path):
    m = re.search(r'_(\d+)\.json$', path)
    return int(m.group(1)) if m else 0


def load_preds(run):
    """Prediction records of a run folder in shard order (finished and tmp_ shards; a finished file wins). Returns (records, skipped files)."""
    by, skipped = {}, []
    for f in glob.glob(os.path.join(run, 'predictions', '*', '*.json')):
        n = shard_no(f)
        tmp = os.path.basename(f).startswith('tmp_')
        if n in by and tmp:
            continue
        try:
            by[n] = json.load(open(f))
        except Exception as e:      # unreadable (permissions, half-written)
            skipped.append(f'{os.path.basename(f)} ({type(e).__name__})')
    recs = []
    for n in sorted(by):
        d = by[n]
        recs += [d[k] for k in sorted(d, key=int)] if isinstance(d, dict) else list(d)
    return recs, skipped


def first_user(item):
    return next(d['content'] for d in item['dialogs'] if d['role'] == 'user')


def category(item):
    g = item['gt_answer']
    if isinstance(g, list):
        return 'open'
    if 'whitelist' in g:
        return 'objective'
    if 'kind' in g:
        return 'timeline'
    if 'rules' in g:
        return 'comment'
    return 'other'


def rec_question(rec):
    q = rec['origin_prompt'][0]
    if isinstance(q, list):
        q = q[0]
    return q['content'] if isinstance(q, dict) else q


_DS = {}


def categorize(recs):
    """Question type of each record, from the dataset row it came from (the run's rows are in dataset order); None when the texts do not match."""
    if not _DS:
        _DS['full'] = list(json.loads((DATA / 'dataset.json').read_text()).values())
        _DS['sub'] = list(json.loads((DATA / 'dataset_subset200.json').read_text()).values())
    cands = ([_DS['sub']] if len(recs) <= 200 else []) + [_DS['full']]
    for items in cands:
        if len(items) < len(recs):
            continue
        ok = sum(1 for r, it in zip(recs, items) if rec_question(r) == first_user(it))
        if ok >= 0.97 * len(recs):
            return [category(it) for it in items[:len(recs)]]
    return [None] * len(recs)


# ---------------------------------------------------------------- trajectory statistics
def msgs(rec):
    p = rec['prediction']
    return p[0] if p and isinstance(p[0], list) else p


def has_no_final(ms):
    last = next((m for m in reversed(ms) if m['role'] == 'assistant'), None)
    return (last is None) or bool(last.get('error')) or not (last.get('content') or '').strip() or bool(last.get('tool_calls'))


def end_stats(recs, cats):
    S = dict(n=len(recs), calls=0, noaction=0, err=collections.Counter(), tools=collections.Counter(), tool_err=collections.Counter(),
             calls_q=[], zero=0, no_final=0, maxturn=0, dup=0, first=collections.Counter(), msgs_q=[],
             bycat=collections.defaultdict(lambda: dict(n=0, calls=0, no_final=0, zero=0)))
    for rec, cat in zip(recs, cats):
        ms = msgs(rec)
        nc, prev = 0, None
        for m in ms:
            if m['role'] != 'assistant':
                continue
            if m.get('error'):
                S['err'][m['error'].get('type', '?')] += 1
            for tc in (m.get('tool_calls') or [])[:1]:
                name = tc['function']['name']
                if name == 'NoAction':
                    S['noaction'] += 1
                    continue
                nc += 1
                S['tools'][name] += 1
                if m.get('error'):
                    S['tool_err'][name] += 1
                sig = (name, json.dumps(tc['function'].get('arguments'), sort_keys=True, default=str))
                S['dup'] += prev == sig
                prev = sig
                if nc == 1:
                    S['first'][name] += 1
        S['calls'] += nc
        S['calls_q'].append(nc)
        S['msgs_q'].append(sum(1 for m in ms if m['role'] == 'assistant'))
        S['zero'] += nc == 0
        nofin = has_no_final(ms)
        S['no_final'] += nofin
        S['maxturn'] += nc >= 10
        c = S['bycat'][cat or 'unknown']
        c['n'] += 1
        c['calls'] += nc
        c['no_final'] += nofin
        c['zero'] += nc == 0
    return S


def step_stats(recs):
    S = dict(n=len(recs), steps=0, tool_steps=0, answer_steps=0, err=collections.Counter(), no_final=0)
    for rec in recs:
        ms = [m for m in msgs(rec) if m['role'] == 'assistant']
        for m in ms:
            S['steps'] += 1
            if m.get('error'):
                S['err'][m['error'].get('type', '?')] += 1
            tcs = m.get('tool_calls')
            if tcs and tcs[0]['function']['name'] != 'NoAction':
                S['tool_steps'] += 1
            elif m.get('content') and not m.get('error'):
                S['answer_steps'] += 1
        S['no_final'] += has_no_final(ms)
    return S


# ---------------------------------------------------------------- formatting helpers
def pct(a, b):
    return f'{100 * a / b:.1f}%' if b else '-'


def fmt(v, nd=2):
    return '-' if v is None else f'{v:.{nd}f}'


def table(header, rows):
    rows = [[str(x) for x in r] for r in rows]
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda r: '  '.join(x.ljust(w) if i == 0 else x.rjust(w) for i, (x, w) in enumerate(zip(r, widths)))
    return '\n'.join([line(header), line(['-' * w for w in widths])] + [line(r) for r in rows])


def run_dirs():
    out = []
    for md in sorted(glob.glob(str(ROOT / '*'))):
        name = os.path.basename(md)
        if name.startswith('_') or not os.path.isdir(md):
            continue
        for sub in sorted(os.listdir(md)):
            for run in sorted(glob.glob(os.path.join(md, sub, '*', 'predictions'))):
                out.append((name, sub, os.path.dirname(run)))
    return out


def run_time(run):
    cfgs = glob.glob(os.path.join(run, 'configs', '*'))
    st = min(os.path.getmtime(c) for c in cfgs) if cfgs else None
    fs = glob.glob(os.path.join(run, 'predictions', '*', '*.json'))
    en = max(os.path.getmtime(f) for f in fs) if fs else None
    return st, en


def ts(t):
    return '-' if not t else datetime.datetime.fromtimestamp(t).strftime('%m-%d %H:%M')

