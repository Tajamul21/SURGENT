#!/usr/bin/env python3
"""Stage 2: 800 timeline questions from the Cataract-1K step annotations, with fixed, automatically graded answers.

Every question is built from the annotated step times (and, for type 8, the annotators' event notes) by a fixed
template; the script computes the gold answer and its tolerance. GPT-6 Astra may then reword a question (`reword`),
but it never sees or sets the answer: the rewording must keep every number, step name and ordinal of the template,
and a blind GPT call that sees only the video's annotated timeline must reach the gold answer from the reworded
question. Otherwise the template wording is kept.

Types (and how many): 1 phase at a time (120), 2 start and end of a step (160), 3 duration (120), 4 gap between
two steps (100), 5 which of two steps is longer (100), 6 share of the surgery (60), 7 how many times (40),
8 when / during which step a noted event happens (100).

Robust to annotation noise: categorical answers must not change if any step boundary moves by 2 s (time points at
least 3 s inside a step, compared durations differ by more than 8 s); numeric tolerances are at least twice the
change a 1 s boundary error can cause (annotators agree within about 1 s).

Run (any Python 3, stdlib only, from this folder):
    python gen_timeline_qa.py build                 # questions.jsonl (templates + gold), no GPT call
    export GPT_ASTRA_KEY=...
    python gen_timeline_qa.py reword --limit 10     # smoke test of the GPT rewording; resumable
    python gen_timeline_qa.py reword                # all 800
    python gen_timeline_qa.py stats
    python gen_timeline_qa.py export                # dataset.json (SURGENT format), questions_readable.json, questions.csv
    python gen_timeline_qa.py baseline              # question-only baseline (GPT without the video)
"""
import argparse
import collections
import concurrent.futures as cf
import csv
import glob
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'phase_comment_qa'))
import gen_comment_qa as cq   # annotation parsing, step names and synonyms, GPT gateway client

QUESTIONS = os.path.join(HERE, 'questions.jsonl')
REWORDS = os.path.join(HERE, 'rewords.jsonl')
BASELINE = os.path.join(HERE, 'baseline_text_only.jsonl')
COMMENTS = os.path.join(HERE, '..', 'phase_comment_qa', 'comments.jsonl')
SEED = 0

COUNTS = {1: 120, 2: 160, 3: 120, 4: 100, 5: 100, 6: 60, 7: 40, 8: 100}
TYPE_NAMES = {1: 'phase_at_time', 2: 'step_start_end', 3: 'step_duration', 4: 'gap_between_steps',
              5: 'longer_step', 6: 'share_of_surgery', 7: 'how_many_times', 8: 'event'}
MAIN = ['01', '02', '12', '03', '04', '05', '06', '07', '08', '09']

INSIDE = 3.0          # s: a time point / event this far inside a step (categorical answers survive a 2 s shift)
TOL_TIME = 3.0        # s, start/end of a step
TOL_EVENT = 5.0       # s, time of a noted event (a note marks one moment of an ongoing action)
TOL_PCT = 5.0         # percentage points
MIN_LONGER_DIFF = 8.0  # s: two durations compared must differ by more than this (each may move 4 s)


def tol_len(x):
    """Tolerance for a duration or gap: 4 s or 10%, whichever is larger (a 1 s boundary error moves it 2 s)."""
    return round(max(4.0, 0.1 * x), 1)


# How a noted event is said in a type-8 question ("At what time, in seconds, <phrase>?").
EVENT_PHRASE = {
    'lens_adjust': 'is the intraocular lens repositioned',
    'main_incision_redo': 'is the main incision made again or widened',
    'side_incision_extra': 'is an additional side incision made',
    'hydro_repeat': 'is hydrodissection performed again',
    'ovd_extra': 'is viscoelastic removed again with the irrigation-aspiration handpiece',
    'visco_extra': 'is additional viscoelastic injected',
    'phaco_extra': 'is phacoemulsification performed again',
    'cortical_extra': 'does the surgeon try to remove leftover cortical material',
    'device_14': 'is trypan blue used',
    'device_15': 'are iris hooks used',
    'device_16': 'is a Malyugin ring used',
    'pcr': 'does the posterior capsule rupture',
    'iris_prolapse': 'does the iris prolapse',
    'lens_reinsert': 'is lens insertion attempted again',
    'ring_stitch': 'is a stitch placed to stabilize the ring',
    'pause': 'is the surgery paused',
}
TIMES_WORD = ['', ' for the first time', ' for the second time', ' for the third time', ' for the fourth time',
              ' for the fifth time', ' for the sixth time']
NUM_WORDS = {'once': 1, 'one': 1, 'twice': 2, 'two': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5, 'six': 6}


# ---------------------------------------------------------------- videos

def load_videos():
    """{case: dict(segments, cataract segments, comments, artifacts, video path)} for every annotated video."""
    vids = {f: os.path.join(d, f) for d in cq.VIDEO_DIRS if os.path.isdir(d) for f in os.listdir(d)}
    notes = collections.defaultdict(list)
    for c in cq.read_jsonl(COMMENTS):
        notes[c['case']].append(c)
    out = {}
    for path in sorted(glob.glob(os.path.join(cq.ANN_DIR, 'bundle*', 'case_*.txt'))):
        case = os.path.basename(path)[:-4]
        if case + '.mp4' not in vids:
            continue
        _, segs = cq.read_case(path)
        main = [s for s in segs if s['step'] in MAIN]
        if len(main) < 5:
            continue
        # steps whose start or end is the edge of the recording, or that are noted as not recorded / not done
        edge = {(c['category'], c['event_step']) for c in notes[case]
                if c['category'] in ('starts_mid', 'ends_early', 'not_recorded', 'step_absent')}
        out[case] = dict(case=case, video=vids[case + '.mp4'], segs=segs, main=main, comments=notes[case],
                         starts_mid={s for k, s in edge if k == 'starts_mid'},
                         ends_early={s for k, s in edge if k == 'ends_early'})
    return out


# notes of an extra occurrence of a step ("visco injection during phacoemulsification") that are not separate steps
NOTE_STEP = {'visco_extra': 'viscoelastic injection', 'ovd_extra': 'OVD removal', 'hydro_repeat': 'hydrodissection',
             'main_incision_redo': 'main incision', 'side_incision_extra': 'side incision',
             'phaco_extra': 'phacoemulsification', 'cortical_extra': 'cortical removal', 'wound_extra': 'wound closure',
             'lens_reinsert': 'lens insertion'}


def noted(v):
    """Steps with extra occurrences noted only as events: their count, ordinals, duration and share are ambiguous."""
    return {NOTE_STEP[c['category']] for c in v['comments'] if c['category'] in NOTE_STEP}


def label(v, seg):
    """'capsulorhexis', or 'the second viscoelastic injection' when the step happens more than once."""
    return cq.step_label(v['main'], seg)


def clean(v, seg):
    """The step's start and end are real step boundaries (not the start or end of the recording), and no extra
    occurrence of it is noted as an event."""
    return seg['name'] not in noted(v) and seg['name'] not in v['starts_mid'] and seg['name'] not in v['ends_early'] and \
        not (seg is v['main'][0] and v['starts_mid']) and not (seg is v['main'][-1] and v['ends_early'])


def dur(s):
    return s['end'] - s['start']


# ---------------------------------------------------------------- candidates per type (template, gold, tolerance)

def cands_phase_at_time(v, rng):
    for s in v['main']:
        lo, hi = s['start'] + INSIDE, s['end'] - INSIDE
        if hi - lo < 1:
            continue
        t = int(round(rng.uniform(lo, hi)))
        if not lo <= t <= hi:
            continue
        yield dict(key_step=s['step'], template=f'Which surgical phase is being performed at {t} s in this video?',
                   gold=dict(kind='step', answer=s['name']), facts=dict(time_s=t))


def cands_start_end(v, rng):
    for s in v['main']:
        if dur(s) < 2 or not clean(v, s):
            continue
        L = label(v, s)
        yield dict(key_step=s['step'], template=f'At what times, in seconds, does {L} start and end in this video?',
                   gold=dict(kind='interval', answer=[round(s['start'], 1), round(s['end'], 1)], tolerance=TOL_TIME),
                   facts=dict(step=L))


def cands_duration(v, rng):
    for s in v['main']:
        if dur(s) < 8 or not clean(v, s):   # very short steps: the tolerance would make any small guess right
            continue
        L = label(v, s)
        d = round(dur(s), 1)
        yield dict(key_step=s['step'], template=f'How many seconds does {L} last in this video?',
                   gold=dict(kind='number', answer=d, tolerance=tol_len(d), unit='s'), facts=dict(step=L))


def cands_gap(v, rng):
    m = v['main']
    for i, a in enumerate(m):
        for b in m[i + 1:i + 3]:   # the next step, or the one after it
            g = round(b['start'] - a['end'], 1)
            if g < 5 or not (clean(v, a) and clean(v, b)):
                continue
            A, B = label(v, a), label(v, b)
            yield dict(key_step=a['step'], template=f'How many seconds pass between the end of {A} and the start of '
                                                    f'{B} in this video?',
                       gold=dict(kind='number', answer=g, tolerance=tol_len(g), unit='s'), facts=dict(steps=[A, B]))


def cands_longer(v, rng):
    m = [s for s in v['main'] if clean(v, s)]
    for i, a in enumerate(m):
        for b in m[i + 1:]:
            da, db = dur(a), dur(b)
            lo, hi = sorted((da, db))
            # robust (each duration may move 4 s) but not obvious from general knowledge (within a factor of 2)
            if hi - lo <= MIN_LONGER_DIFF or hi > 2 * lo:
                continue
            x, y = (a, b) if rng.random() < 0.5 else (b, a)
            X, Y = label(v, x), label(v, y)
            win = X if dur(x) > dur(y) else Y
            yield dict(key_step=a['step'], template=f'Which takes longer in this surgery: {X} or {Y}?',
                       gold=dict(kind='choice', answer=win, options=[X, Y],
                                 answer_step=(x if dur(x) > dur(y) else y)['name'],
                                 other_step=(y if dur(x) > dur(y) else x)['name']),
                       facts=dict(steps=[X, Y], durations_s=[round(dur(x), 1), round(dur(y), 1)]))


def share(v, name, shift=0.0):
    """Percent of the surgery (first step start to last step end) spent on all occurrences of a step; shift moves
    every boundary of that step outward (+) or inward (-)."""
    span = v['main'][-1]['end'] - v['main'][0]['start']
    tot = sum(max(0.0, dur(s) + 2 * shift) for s in v['main'] if s['name'] == name)
    return 100 * tot / span


def cands_share(v, rng):
    if v['starts_mid'] or v['ends_early']:
        return
    for name in sorted({s['name'] for s in v['main']} - noted(v)):
        p = share(v, name)
        if p < 4:   # tiny shares: any small guess would be within the tolerance
            continue
        if any(abs(share(v, name, d) - p) > TOL_PCT / 2 for d in (-1, 1)):
            continue
        n = sum(s['name'] == name for s in v['main'])
        what = name if n == 1 else f'{name} (all {n} times together)'
        yield dict(key_step=next(k for k, x in cq.STEPS.items() if x == name),
                   template=f'What percentage of the surgery, from the start of the first step to the end of the '
                            f'last step, is spent on {what}?',
                   gold=dict(kind='number', answer=round(p, 1), tolerance=TOL_PCT, unit='%'), facts=dict(step=name))


def cands_count(v, rng):
    # viscoelastic injections only: 1, 2, 3 or 4 in these videos (OVD removal is nearly always once: guessable)
    n = sum(s['name'] == 'viscoelastic injection' for s in v['main'])
    if n and 'viscoelastic injection' not in noted(v):
        yield dict(key_step='12', template='How many separate times is viscoelastic injected into the eye in this '
                                           'surgery?', gold=dict(kind='count', answer=n), facts=dict(count=n))


def cands_event(v, rng):
    for c in v['comments']:
        cat = c['category']
        if cat not in EVENT_PHRASE:
            continue
        same = sorted(x['time'] for x in v['comments'] if x['category'] == cat)
        k = same.index(c['time']) + 1
        ord_ = TIMES_WORD[k] if len(same) > 1 and k < len(TIMES_WORD) else ''
        if len(same) > 1 and (not ord_ or cat in NOTE_STEP):   # "again ... for the second time" is ambiguous
            continue
        phrase = EVENT_PHRASE[cat] + ord_
        yield dict(key_step=cat, template=f'At what time, in seconds, {phrase} in this video?',
                   gold=dict(kind='time', answer=round(c['time'], 1), tolerance=TOL_EVENT),
                   facts=dict(event=cat, comment=c['text']), sub='when')
        act = c['active']
        # "during which step" only inside a step, and never for the lens (it is nearly always during OVD removal)
        if cat != 'lens_adjust' and act and act['margin'] >= INSIDE and act['name'] in cq.STEPS.values() \
                and act['name'] != NOTE_STEP.get(cat):   # not "more viscoelastic removed during OVD removal"
            yield dict(key_step=cat, template=f'During which surgical phase {phrase} in this video?',
                       gold=dict(kind='step', answer=act['name']), facts=dict(event=cat, comment=c['text']),
                       sub='during')


GENERATORS = {1: cands_phase_at_time, 2: cands_start_end, 3: cands_duration, 4: cands_gap, 5: cands_longer,
              6: cands_share, 7: cands_count, 8: cands_event}


def pick(cands, n, rng, balance_key, used=None):
    """n candidates spread over videos (fewest questions per video first, across all types) and balanced over
    balance_key."""
    rng.shuffle(cands)
    groups = collections.defaultdict(list)
    for c in cands:
        groups[balance_key(c)].append(c)
    chosen = []
    used = collections.Counter() if used is None else used
    for cap in (1, 2, 3, 4, 99):
        order = sorted(groups)
        progress = True
        while len(chosen) < n and progress:
            progress = False
            for g in order:
                pool = groups[g]
                for i, c in enumerate(pool):
                    if used[c['case']] < cap:
                        chosen.append(pool.pop(i))
                        used[c['case']] += 1
                        progress = True
                        break
                if len(chosen) >= n:
                    break
        if len(chosen) >= n:
            break
    return chosen


def build():
    rng = random.Random(SEED)
    videos = load_videos()
    items, per_video, used = [], collections.Counter(), collections.Counter()
    for t in sorted(COUNTS):
        cands = []
        for case, v in sorted(videos.items()):
            for c in GENERATORS[t](v, rng):
                c.update(case=case, video=v['video'], type=t, type_name=TYPE_NAMES[t])
                cands.append(c)
        if t == 7:   # answers 1, 2 and 3+ in equal shares, so "always 2" (the usual number) gets only a third
            got = []
            for bucket, n in ((1, 13), (2, 14), (3, 13)):
                got += pick([c for c in cands if min(c['facts']['count'], 3) == bucket], n, rng,
                            lambda c: c['facts']['count'], used)
        elif t == 8:
            whens = pick([c for c in cands if c['sub'] == 'when'], 60, rng, lambda c: c['key_step'], used)
            durs = pick([c for c in cands if c['sub'] == 'during'], COUNTS[t] - len(whens), rng,
                        lambda c: c['key_step'], used)
            got = whens + durs
        else:
            got = pick(cands, COUNTS[t], rng, lambda c: c['key_step'], used)
        print(f'type {t} {TYPE_NAMES[t]:18s}: {len(cands):5d} candidates -> {len(got)}', file=sys.stderr)
        items += got
    with open(QUESTIONS, 'w', encoding='utf-8') as f:
        for i, it in enumerate(items):
            it['key'] = str(i)
            per_video[it['case']] += 1
            f.write(json.dumps(it) + '\n')
    print(f'{len(items)} questions over {len(per_video)} videos (max {max(per_video.values())} per video) -> '
          f'{QUESTIONS}', file=sys.stderr)


def valid(it, v):
    """Whether a built question still satisfies the current rules (types 1 and 8 by their own checks)."""
    t = it['type']
    if t in (2, 3, 4, 5, 6):
        return not any(re.search(cq.STEP_RE[n], it['template'], re.I) for n in noted(v))
    if t == 7:
        return 'viscoelastic injection' not in noted(v)
    if t == 8 and it.get('sub') == 'during':
        return it['gold']['answer'] != NOTE_STEP.get(it['facts']['event'])
    if t == 8 and it['facts']['event'] in NOTE_STEP and re.search(r' for the \w+ time ', it['template']):
        return False   # "removed again ... for the second time": second overall or second extra one?
    return True


def cmd_repair(args):
    """Bring questions.jsonl up to the current rules without rebuilding: replace invalid questions by new ones of
    the same type (same step where possible), re-phrase type-8 templates, and drop the rewordings of every changed
    question so that only those are reworded again."""
    rng = random.Random(SEED + 1)
    videos = load_videos()
    items = cq.read_jsonl(QUESTIONS)
    have = {(it['case'], it['template']) for it in items}
    per_video = collections.Counter(it['case'] for it in items)
    changed = set()
    for it in items:
        v = videos[it['case']]
        if it['type'] == 8:   # same note, same answer: the template follows the current phrase
            cat = it['facts']['event']
            new = re.sub(r'(At what time, in seconds, |During which surgical phase ).*?((?: for the \w+ time)? in '
                         r'this video\?)$', lambda m: m.group(1) + EVENT_PHRASE[cat] + m.group(2), it['template'])
            if new != it['template']:
                have.discard((it['case'], it['template']))
                it['template'] = new
                have.add((it['case'], new))
                changed.add(it['key'])
        if valid(it, v):
            continue
        pool = [dict(c, case=case, video=w['video'], type=it['type'], type_name=it['type_name'])
                for case, w in sorted(videos.items()) if per_video[case] < 4
                for c in GENERATORS[it['type']](w, rng) if (case, c['template']) not in have]
        if it['type'] == 8:
            pool = [c for c in pool if c.get('sub') == it.get('sub')]
        if it['type'] == 7:   # keep the answer balance
            pool = [c for c in pool if min(c['facts']['count'], 3) == min(it['gold']['answer'], 3)]
        same = [c for c in pool if c['key_step'] == it['key_step']] or pool
        if not same:
            print(f'  {it["key"]}: no replacement found, kept', file=sys.stderr)
            continue
        new = rng.choice(same)
        print(f'  {it["key"]} {it["type_name"]}: {it["case"]} "{it["template"][:60]}" -> {new["case"]} '
              f'"{new["template"][:60]}"', file=sys.stderr)
        per_video[it['case']] -= 1
        per_video[new['case']] += 1
        have.discard((it['case'], it['template']))
        have.add((new['case'], new['template']))
        key = it['key']
        it.clear()
        it.update(new, key=key)
        changed.add(key)
    with open(QUESTIONS, 'w', encoding='utf-8') as f:
        for it in items:
            f.write(json.dumps(it) + '\n')
    rw = [r for r in cq.read_jsonl(REWORDS) if r['key'] not in changed]
    with open(REWORDS, 'w', encoding='utf-8') as f:
        for r in rw:
            f.write(json.dumps(r) + '\n')
    print(f'{len(changed)} questions changed; their rewordings were dropped (run reword again)', file=sys.stderr)


# ---------------------------------------------------------------- grading (no LLM judge)

def numbers(text):
    """Numbers in an answer, in order; "2:05" is read as 125 s."""
    out = []
    for m in re.finditer(r'(\d+):([0-5]\d)(?:\.\d+)?|\d+(?:\.\d+)?', str(text)):
        out.append(int(m.group(1)) * 60 + int(m.group(2)) if m.group(1) else float(m.group()))
    return out


def grade(gold, ans):
    a = str(ans or '').strip()
    k = gold['kind']
    if k == 'step':
        return cq.norm_step(a) == gold['answer']
    if k == 'choice':
        # the option named first in the answer is the choice; with the same step in both options, the ordinal
        # ("the second viscoelastic injection") must be there too
        def first_pos(opt):
            name = next((n for n in cq.STEPS.values() if re.search(cq.STEP_RE[n], opt, re.I)), None)
            m = re.search(cq.STEP_RE[name], a, re.I) if name else None
            if not m:
                return None
            o = re.search(r'\b(first|second|third|fourth|fifth)\b', opt, re.I)
            if o and gold['answer_step'] == gold['other_step']:
                m = re.search(r'\b' + o.group(1) + r'\b', a, re.I)
            return m.start() if m else None
        pos = {o: first_pos(o) for o in gold['options']}
        named = [o for o, p in pos.items() if p is not None]
        return bool(named) and min(named, key=lambda o: pos[o]) == gold['answer']
    if k == 'interval':
        n = numbers(a)
        return len(n) >= 2 and abs(n[0] - gold['answer'][0]) <= gold['tolerance'] and \
            abs(n[1] - gold['answer'][1]) <= gold['tolerance']
    if k in ('number', 'time'):
        n = numbers(a)
        return bool(n) and abs(n[0] - gold['answer']) <= gold['tolerance']
    if k == 'count':
        n = numbers(a)
        if not n:
            w = re.search(r'\b(' + '|'.join(NUM_WORDS) + r')\b', a.lower())
            n = [NUM_WORDS[w.group(1)]] if w else []
        return bool(n) and n[0] == gold['answer']
    return False


# ---------------------------------------------------------------- GPT rewording (never the answer)

REWORD_SYSTEM = """You reword questions for a video question answering benchmark on cataract surgery videos. An AI
agent gets only the full surgery video and the question, and uses tools to look at the video. Rewrite the given
question in natural, clinical English, varying the wording, but keep its meaning exactly:
- keep every number exactly as written (same value, same unit), and add no other number;
- keep every step name (or a clear synonym) and every ordinal ("the second viscoelastic injection", "for the first
  time"), so it is still clear which step or which occurrence is meant;
- keep "start", "end", "between the end of X and the start of Y" and similar exactly as precise as in the original;
- add no information, no hint about the answer, no answer format, and no options.
Reply with JSON only: {"question": "..."}"""

SOLVER = """You are checking a benchmark question. Below is the complete expert annotation of one cataract surgery
video: every step with its start and end time in seconds, and every unusual event the experts noted. Treat it as the
full truth about the video and answer the question from it alone. "The surgery" runs from the start of the first step
to the end of the last step. Give a short answer: a step name, a number, or two numbers (start and end).
Reply with JSON only: {"answer": "...", "ambiguous": true|false, "reason": "<one sentence>"}"""


def must_keep(it):
    """Numbers, step names and ordinals a rewording has to keep."""
    nums = sorted(numbers(it['template']))
    names = [n for n in cq.STEPS.values() if re.search(cq.STEP_RE[n], it['template'], re.I)]
    ords = re.findall(r'\b(first|second|third|fourth|fifth|sixth)\b', it['template'], re.I)
    return nums, names, [o.lower() for o in ords]


def check_reword(it, q):
    errs = []
    nums, names, ords = must_keep(it)
    if sorted(numbers(q)) != nums:
        errs.append(f'the numbers must be exactly {nums or "none"} (found {sorted(numbers(q)) or "none"})')
    for n in names:
        if not re.search(cq.STEP_RE[n], q, re.I):
            errs.append(f'the step "{n}" must still be named (or a listed synonym: {cq.STEP_ALIASES.get(n, [])})')
    for o in ords:
        if not re.search(r'\b' + o + r'\b', q, re.I):
            errs.append(f'the ordinal "{o}" must be kept')
    if re.search(r'\boptions?\b|\bchoose\b|answer (with|in)\b', q, re.I):
        errs.append('add no answer format and no options')
    if len(q.split()) > 45:
        errs.append('at most about 40 words')
    return errs


def timeline_text(v):
    steps = '\n'.join(f'- {s["name"]}: {s["start"]:.1f}-{s["end"]:.1f} s' for s in v['segs'])
    ev = '\n'.join(f'- at {c["time"]:.1f} s: {c["text"] or cq.EVENT_TEXT(c["category"])}' for c in v['comments'])
    return f'Steps:\n{steps}\n\nNoted events:\n{ev or "- none"}'


def reword_one(it, v, args, key):
    usage = {'input_tokens': 0, 'output_tokens': 0}
    msgs = [{'role': 'user', 'content': [{'type': 'input_text', 'text': f'Question to reword:\n{it["template"]}'}]}]
    errs, q, solver = [], None, None
    for attempt in range(args.max_fixes + 1):
        reply, u = cq.chat(msgs, REWORD_SYSTEM, args, key, args.effort)
        cq.add_usage(usage, u)
        msgs.append({'role': 'assistant', 'content': reply})
        try:
            q = (cq.parse_json(reply).get('question') or '').strip()
            errs = check_reword(it, q)
        except (ValueError, json.JSONDecodeError) as e:
            q, errs = None, [f'reply was not valid JSON: {e}']
        if not errs:
            sreply, su = cq.chat([{'role': 'user', 'content': [{'type': 'input_text', 'text':
                                  timeline_text(v) + f'\n\nQuestion:\n{q}'}]}], SOLVER, args, key, args.verify_effort)
            cq.add_usage(usage, su)
            try:
                solver = cq.parse_json(sreply)
            except (ValueError, json.JSONDecodeError):
                solver = {'answer': sreply, 'ambiguous': True}
            if solver.get('ambiguous'):
                errs = [f'a reader of the annotation found it ambiguous: {solver.get("reason")}']
            elif not grade(it['gold'], solver.get('answer')):
                errs = [f'a reader of the annotation answered "{solver.get("answer")}", which is not the answer of '
                        f'the original question; the meaning changed']
        if not errs:
            break
        msgs.append({'role': 'user', 'content': [{'type': 'input_text', 'text':
                     'The rewording failed these checks:\n' + '\n'.join(f'- {e}' for e in errs) +
                     '\nRewrite it again. Reply with the same JSON.'}]})
    return dict(key=it['key'], status='ok' if not errs else 'template', question=q if not errs else None,
                errors=errs, solver=solver, usage=usage)


def cmd_reword(args):
    key = os.environ.get('GPT_ASTRA_KEY')
    if not key:
        sys.exit('set GPT_ASTRA_KEY first')
    items = cq.read_jsonl(QUESTIONS)
    if args.keys:
        items = [it for it in items if it['key'] in set(args.keys.split(','))]
    items = items[:args.limit]
    done = {r['key'] for r in cq.read_jsonl(REWORDS)}
    todo = [it for it in items if it['key'] not in done]
    videos = load_videos()
    print(f'{len(items)} questions, {len(items) - len(todo)} done, {len(todo)} to reword -> {REWORDS}', file=sys.stderr)

    def work(it):
        try:
            return reword_one(it, videos[it['case']], args, key)
        except Exception as e:   # retried on the next run
            return dict(key=it['key'], status='error', errors=[repr(e)], usage={'input_tokens': 0, 'output_tokens': 0})

    with cf.ThreadPoolExecutor(args.concurrency) as ex, open(REWORDS, 'a', encoding='utf-8') as f:
        for i, r in enumerate(ex.map(work, todo), 1):
            if r['status'] != 'error':
                f.write(json.dumps(r) + '\n')
                f.flush()
            print(f'[{i}/{len(todo)}] {r["key"]} {r["status"]} {(r.get("question") or "")[:90]}', file=sys.stderr)


# ---------------------------------------------------------------- outputs

def final_items():
    rw = {r['key']: r for r in cq.read_jsonl(REWORDS)}
    out = []
    for it in cq.read_jsonl(QUESTIONS):
        r = rw.get(it['key'])
        it['question'] = r['question'] if r and r['status'] == 'ok' else it['template']
        it['wording'] = 'gpt' if r and r['status'] == 'ok' else 'template'
        out.append(it)
    return out


def cmd_stats(args):
    items = final_items()
    print('questions:', len(items), '| by type:', dict(collections.Counter(it['type_name'] for it in items)))
    print('wording:', dict(collections.Counter(it['wording'] for it in items)))
    rw = cq.read_jsonl(REWORDS)
    if rw:
        u = [r['usage'] for r in rw]
        cost = (sum(x['input_tokens'] for x in u) * cq.PRICE_IN + sum(x['output_tokens'] for x in u) * cq.PRICE_OUT) / 1e6
        print(f'reworded {len(rw)}: {sum(r["status"] == "ok" for r in rw)} ok, '
              f'{sum(r["status"] == "template" for r in rw)} kept the template; about ${cost:.2f}')


def cmd_export(args):
    items = final_items()
    tools = json.load(open(cq.TOOL_SOURCE))['0']['tools'] if os.path.exists(cq.TOOL_SOURCE) else []
    data, readable = {}, []
    for i, it in enumerate(items):
        video = os.path.join('videos', it['case'] + '.mp4')
        if not os.path.exists(os.path.join(HERE, video)):
            video = it['video']
        data[str(i)] = dict(qid=f'{it["case"]}-t{it["type"]}-{it["key"]}', type=it['type_name'], tools=tools,
                            files=[dict(type='video', path=video)],
                            dialogs=[dict(role='user', content=it['question']),
                                     dict(role='assistant', content=json.dumps(it['gold']['answer']))],
                            gt_answer=it['gold'])
        readable.append(dict(key=it['key'], type=it['type_name'], case=it['case'], video=video,
                             question=it['question'], template=it['template'], wording=it['wording'],
                             answer=it['gold']['answer'],
                             **{k: it['gold'][k] for k in ('tolerance', 'unit', 'options') if k in it['gold']},
                             facts=it['facts']))
    json.dump(data, open(os.path.join(HERE, 'dataset.json'), 'w'), indent=1)
    json.dump(readable, open(os.path.join(HERE, 'questions_readable.json'), 'w'), indent=2, ensure_ascii=False)
    with open(os.path.join(HERE, 'questions.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['key', 'type', 'case', 'question', 'answer', 'tolerance', 'wording'])
        for r in readable:
            w.writerow([r['key'], r['type'], r['case'], r['question'], json.dumps(r['answer']),
                        r.get('tolerance', ''), r['wording']])
    print(f'{len(data)} questions -> dataset.json, questions_readable.json, questions.csv')


BLIND = """You answer questions about cataract surgery videos, but you cannot see the video: you only get the
question. Use what you know about cataract surgery to give your single best guess: a phase name, a number, or two
numbers. Never refuse. Reply with JSON only: {"answer": "<best guess>"}"""


def cmd_baseline(args):
    key = os.environ.get('GPT_ASTRA_KEY')
    if not key:
        sys.exit('set GPT_ASTRA_KEY first')
    items = {it['key']: it for it in final_items()}
    done = {r['key'] for r in cq.read_jsonl(BASELINE) if r.get('question') == items.get(r['key'], {}).get('question')}
    todo = [it for k, it in items.items() if k not in done][:args.limit]

    def work(it):
        try:
            reply, u = cq.chat([{'role': 'user', 'content': [{'type': 'input_text', 'text': it['question']}]}],
                               BLIND, args, key, args.effort)
            try:
                ans = cq.parse_json(reply).get('answer', '')
            except (ValueError, json.JSONDecodeError):
                ans = reply
            return dict(key=it['key'], type=it['type_name'], question=it['question'], answer=ans, usage=u)
        except Exception as e:
            return dict(key=it['key'], error=repr(e))

    with cf.ThreadPoolExecutor(args.concurrency) as ex, open(BASELINE, 'a', encoding='utf-8') as f:
        for i, r in enumerate(ex.map(work, todo), 1):
            if 'answer' in r:
                f.write(json.dumps(r) + '\n')
            print(f'[{i}/{len(todo)}] {r["key"]} {str(r.get("answer"))[:60]}', file=sys.stderr)
    rows = [r for r in {r['key']: r for r in cq.read_jsonl(BASELINE)}.values()
            if r['key'] in items and r.get('question') == items[r['key']]['question']]
    by = collections.defaultdict(list)
    for r in rows:
        by[r['type']].append(grade(items[r['key']]['gold'], r['answer']))
    allv = [x for v in by.values() for x in v]
    print(f'\nquestion-only accuracy (no video): {sum(allv)}/{len(allv)} = {100 * sum(allv) / max(1, len(allv)):.1f}%')
    for t, v in sorted(by.items()):
        print(f'  {t:20s} {sum(v)}/{len(v)} = {100 * sum(v) / len(v):.1f}%')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('build')
    for name in ('reword', 'baseline'):
        g = sub.add_parser(name)
        g.add_argument('--model', default='gpt-6-astra')
        g.add_argument('--effort', default='low', choices=['none', 'low', 'medium', 'high', 'xhigh'])
        g.add_argument('--verify-effort', default='low', choices=['none', 'low', 'medium', 'high', 'xhigh'])
        g.add_argument('--keys')
        g.add_argument('--limit', type=int)
        g.add_argument('--max-fixes', type=int, default=1)
        g.add_argument('--concurrency', type=int, default=8)
        g.add_argument('--timeout', type=float, default=300)
        g.add_argument('--max-retries', type=int, default=5)
        g.add_argument('--max-output-tokens', type=int, default=4000)
    sub.add_parser('stats')
    sub.add_parser('export')
    sub.add_parser('repair', help='replace questions that break the current rules; keeps all other rewordings')
    args = ap.parse_args()
    dict(build=lambda a: build(), reword=cmd_reword, stats=cmd_stats, export=cmd_export, repair=cmd_repair,
         baseline=cmd_baseline)[args.cmd](args)


if __name__ == '__main__':
    main()
