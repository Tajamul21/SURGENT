#!/usr/bin/env python3
"""Video questions from the annotators' comments in the Cataract-1K step annotations, worded by GPT-6 Astra.

Source: ../annotations/done/bundle*/case_XXXX.txt (public Cataract-1K step labels). Every line whose code ends
in 2 (an event note inside a step), and every trypan blue / iris hook / Malyugin ring flag (codes 140/150/160), is
one comment and gives one question.

The gold answer never comes from GPT. For each comment this script works out, from the annotations alone, which
question types have one answer that cannot change if a step boundary moves by a few seconds (see allowed_types),
and the gold answer for each. GPT picks one of those types and writes the question. Then:
  1. checks in this script: no digits, no answer words, no mention of annotations, ordinal when the event repeats;
  2. a blind GPT call that sees the whole annotation timeline of the video (not which comment the question was made
     from) must answer the question; its answer must equal the gold answer.
If either fails, GPT gets the errors and rewrites (--max-fixes rounds), else the comment is marked failed.

Run (any Python 3, stdlib only, from this folder):
    export GPT_ASTRA_KEY=...
    python gen_comment_qa.py extract                 # comments.jsonl, no GPT call
    python gen_comment_qa.py prompt 0                # exact prompt for comment 0, no GPT call
    python gen_comment_qa.py generate --limit 5      # smoke test; resumable
    python gen_comment_qa.py show 0
    python gen_comment_qa.py stats
    python gen_comment_qa.py generate                # all comments
    python gen_comment_qa.py export                  # dataset.json (SURGENT format) + questions.csv
"""
import argparse
import base64
import collections
import concurrent.futures as cf
import csv
import glob
import json
import os
import random
import math
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ANN_DIR = os.path.join(HERE, '..', 'annotations', 'done')
VIDEO_DIRS = [os.path.join(os.environ.get('SURGENT_VIDEO_ROOT', 'videos'), 'cataract-1k'),           # 1,000 main videos
              os.path.join(os.environ.get('SURGENT_VIDEO_ROOT', 'videos'), 'cataract-1k-phase-set')]  # 56 bundle-1 videos (Synapse syn53395146)
TOOL_SOURCE = os.path.join(HERE, '..', 'rhexis_dataset', 'dataset.json')   # same tool list as the rhexis benchmark
COMMENTS = os.path.join(HERE, 'comments.jsonl')
FRAMES_DIR = os.path.join(HERE, 'frames')   # frames around each comment, for the question writer only
# Stage 1: the answer is always the comment itself (what the surgeon did). Stage 2: step-name / time / yes-no answers.
STAGE = 1


def stage_file(name):
    """questions.jsonl -> questions_stage2.jsonl in stage 2."""
    root, ext = os.path.splitext(name)
    return os.path.join(HERE, name if STAGE == 1 else f'{root}_stage2{ext}')

BASE_URL = os.environ.get('SURGENT_API_BASE', 'https://api.openai.com')
RESPONSES_PATH = '/codex/openai/v1/responses'
PRICE_IN, PRICE_OUT = 10, 50   # $ per million tokens, GPT-6 Astra on the API gateway
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 520, 522, 524}

ALLOW_OPTIONS = False   # multiple-choice questions ("what_happened") are off: the agent gets no options
MARGIN = 3.0        # s; a comment must be this far inside a step for "during which step"
TIME_TOL = 5.0      # s; tolerance for time answers
SEED = 0

# Step codes in the annotation files (not the release class IDs of the paper's Table 2).
STEPS = {'01': 'side incision', '02': 'main incision', '12': 'viscoelastic injection', '03': 'capsulorhexis',
         '04': 'hydrodissection', '05': 'phacoemulsification', '06': 'cortical removal', '07': 'lens insertion',
         '08': 'OVD removal', '09': 'wound closure', '10': 'not cataract surgery'}
STEP_ALIASES = {'side incision': ['paracentesis'], 'viscoelastic injection': ['visco injection', 'ovd injection'], 'phacoemulsification': ['phaco'], 'cortical removal': ['irrigation/aspiration',
                'irrigation and aspiration', 'cortex removal', 'cortical cleanup'], 'lens insertion':
                ['iol insertion', 'lens implantation', 'iol implantation'], 'OVD removal': ['viscoelastic removal',
                'visco removal', 'ovd aspiration'], 'wound closure': ['wound hydration', 'stromal hydration',
                'hydration'], 'capsulorhexis': ['rhexis', 'ccc'], 'main incision': ['clear corneal incision']}
DEVICES = {'14': 'trypan blue', '15': 'iris hooks', '16': 'Malyugin ring'}

# What happened, one wording per category; used for "what happened" options and for the answer-word check.
EVENTS = {
    'lens_adjust': ('The intraocular lens was repositioned or adjusted', r'reposition|adjust|manipulat|rotat|position'),
    'main_incision_redo': ('The main incision was re-made or widened', r'main incision|keratome|widen|re-?made|re-?do'),
    'side_incision_extra': ('An additional side incision was made', r'side incision|paracentesis'),
    'hydro_repeat': ('Hydrodissection was repeated', r'hydrodissect'),
    'ovd_extra': ('More viscoelastic was removed', r'\bovd\b|viscoelastic|visco'),
    'visco_extra': ('More viscoelastic was injected', r'\bovd\b|viscoelastic|visco'),
    'phaco_extra': ('Phacoemulsification was performed again', r'phaco'),
    'cortical_extra': ('Remaining cortical material was removed', r'cortex|cortical'),
    'wound_extra': ('Wound hydration was performed again', r'hydrat|wound'),
    'pcr': ('The posterior capsule ruptured', r'capsul|ruptur|tear'),
}
STANDARD = ['lens_adjust', 'main_incision_redo', 'side_incision_extra', 'hydro_repeat', 'ovd_extra', 'visco_extra']
DEFAULT_CAT = {'07': 'lens_adjust', '02': 'main_incision_redo', '01': 'side_incision_extra', '04': 'hydro_repeat',
               '08': 'ovd_extra', '12': 'visco_extra', '05': 'phaco_extra', '06': 'cortical_extra',
               '09': 'wound_extra'}
STEP_RE = {name: r'\b(' + '|'.join(re.escape(w.lower()) for w in [name] + STEP_ALIASES.get(name, [])) + r')\b'
           for name in STEPS.values()}
# Stage 1 answers: canonical wording, and the regexes an answer must ALL match (case-insensitive) to be correct.
COMMENT_ANSWERS = {
    'lens_adjust': ('The intraocular lens was repositioned or adjusted',
                    [r'\b(lens|iol)\b(?!\s+(fragment|nucleus|material|particle|remnant|piece|epitheli))',
                     r'position|adjust|\bmov(e|ed|es|ing)\b|rotat|manipulat|cent(er|re|ra)|dial|'
                                        r'tilt|shift|nudg|tuck|plac|\bbag\b|unfold']),
    'lens_reinsert': ('The lens insertion was attempted again',
                      [r'\b(lens|iol|cartridge|injector)\b', r'again|second|twice|re-?insert|retr(y|ied)|attempt|'
                                                            r'another|re-?load|re-?inject|withdr|pull']),
    'iris_prolapse': ('The iris prolapsed and was pushed back',
                      [r'\biris\b', r'prolaps|push|bulg|herniat|came out|reposit|tuck|out of']),
    'ring_stitch': ('A stitch was placed to stabilize the ring', [r'stitch|sutur']),
    'pause': ('The surgery was paused', [r'paus|wait|stop|delay|idle|interrupt|resum|break|halt|inactiv|nothing|'
                                         r'no (activity|instrument)']),
    'conj_blade': ('A beveled blade was used on the edges of the cornea and the conjunctiva',
                   [r'blade|knife|\bcut|incis|trim|peritomy|scrap', r'conjunctiv|cornea|limb|edge']),
    'subconj_injection': ('A subconjunctival injection was given and the fluid was squeezed/spread',
                          [r'conjunctiv|subconj', r'inject|fluid|squeez|massag|press|spread']),
    'hydration_cannula': ('The hydration cannula was used a lot',
                          [r'hydrat|cannula|irrigat|\bbss\b|fluid|saline|water|rins']),
    'merged_steps': ('Cortical removal and phacoemulsification were done within the same step',
                     [r'phaco|emulsif|cort(ex|ical)|i/a|irrigat|aspirat',
                      r'same|together|single (step|stage|phase)|one step|1 step|within|combined|simultan|'
                      r'without (a )?separate|no separate|merged|along with|at once|also|as well|during (the )?phaco|'
                      r'alternat|interleav|switch\w* between']),
    'main_incision_redo': ('The main incision was re-made or widened',
                           [r'incision|keratome|\bwound\b', r'main|widen|enlarg|extend|re-?ma(d|k)e|re-?do|redo|'
                                                            r'again|new|second|additional|another|re-?open|twice']),
    'side_incision_extra': ('An additional side incision was made',
                            [r'side[- ]?(port)?[- ]?incision|paracentesis|side[- ]port|stab incision|'
                             r'(additional|second|another|extra|minor|small) incision']),
    'hydro_repeat': ('Hydrodissection was repeated',
                     [r'hydro-?\s?(dis|del)|hydrodis|(inject|irrigat)\w* (saline|bss|fluid)|(saline|bss|fluid) '
                      r'(was )?inject']),
    'ovd_extra': ('More viscoelastic was removed',
                  [r'\bovd\b|visco|healon|\bi/?a\b|irrigation|aspiration',
                   r'remov|aspirat|suction|clear|wash|evacuat|clean|cannula|back|again']),
    'visco_extra': ('More viscoelastic was injected',
                    [r'\bovd\b|visco|healon', r'inject|insert|fill|\badd|instill|re-?form|place|put|\bused?\b|more']),
    'phaco_extra': ('Phacoemulsification was performed again', [r'phaco|emulsif']),
    'cortical_extra': ('Remaining cortical material was removed',
                       [r'cort(ex|ical)|remnant|residual|leftover', r'remov|aspirat|clean|remnant|residual|leftover']),
    'wound_extra': ('Wound hydration was performed', [r'hydrat|wound|closure|seal']),
    'pcr': ('The posterior capsule ruptured', [r'capsul', r'ruptur|tear|break|broke|torn|\brent\b|\bhole\b']),
    'device_14': ('Trypan blue was used to stain the capsule',
                  [r'trypan|vision ?blue|blue dye|\bdye\b|stain']),
    'device_15': ('Iris hooks were used', [r'iris (hook|retractor)|(iris|pupil)\w* retract|retractors?\b|'
                                          r'hooks? (to|on|in|into) (the )?(iris|pupil)']),
    'device_16': ('A Malyugin ring was used', [r'malyugin|pupil(lary)? (expansion |expander )?ring|pupil expander|'
                                              r'\bring\b']),
}
NO_STAGE1 = set()   # every comment is used; ones that break a rule get a rephrased question instead

ORDINALS = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth']
LEAK_RE = re.compile(r'annotat|comment|\blabel|\bnote[sd]?\b|ground[- ]?truth|case[_ ]?\d|\bgold\b|timeline', re.I)

TYPE_HELP = {
    'comment': 'What did the surgeon do at the given moment (answer: the event itself, in a few words)',
    'revisited_step': 'Which earlier step did the surgeon go back to (answer: one step name)',
    'during_step': 'During which step did the event happen (answer: one step name)',
    'what_happened': 'What unusual event happened during the given step (answer: one option letter; '
                     'the options are fixed and added by the script)',
    'when': 'At what time in the video did the event happen (answer: seconds)',
    'not_shown': 'Yes/no question whether the video shows something it does not show (answer: no)',
}
FORMAT = {
    'comment': '',   # no answer-format line: the answer is the event in the agent's own words
    'revisited_step': 'Answer with the name of the surgical step only.',
    'during_step': 'Answer with the name of the surgical step only.',
    'what_happened': 'Answer with the letter of the correct option only.',
    'when': 'Answer with the time in seconds from the start of the video (e.g. 123).',
    'not_shown': 'Answer yes or no.',
}


# ---------------------------------------------------------------- annotations -> comments

def read_case(path):
    rows = []
    for line in open(path, encoding='utf-8', errors='replace'):
        if not line.strip():
            continue
        p = line.rstrip('\n').split('\t')
        code, text = p[1].strip(), (p[2] if len(p) > 2 else '').strip()
        if len(code) > 3:            # 3 files have the note fused to the code with a space
            code, text = code[:3], (code[3:].strip() + ' ' + text).strip()
        rows.append((float(p[0]), code, text))
    rows.sort(key=lambda r: r[0])    # 6 files are not in time order
    segs, open_ = [], {}
    for t, code, _ in rows:
        step, kind = code[:2], code[2]
        if step in DEVICES:
            continue
        if kind == '0':
            open_[step] = t
        elif kind == '1' and step in open_:
            segs.append(dict(step=step, name=STEPS.get(step, step), start=open_.pop(step), end=t))
    segs.sort(key=lambda s: s['start'])
    return rows, segs


def categorize(step, kind, text):
    low = text.lower()
    if 'stitch' in low:
        return 'ring_stitch'
    if re.search(r'without (the )?wound', low):
        return 'not_recorded'
    if step in DEVICES:
        return 'device_' + step
    if re.search(r'before (the )?video|video (begins|starts)|already (in process|began)|in process|in progress', low):
        return 'starts_mid'
    if 'not recorded' in low:
        return 'not_recorded'
    if re.search(r'\bno (hydro|side|main)|missing|did not occur|not in the video|never (done|performed)', low):
        return 'step_absent'
    if re.search(r'video ends', low):
        return 'ends_early'
    if 'paus' in low and step != '12':     # "a long pause then visco injection" stays a visco injection
        return 'pause'
    if 'ruptur' in low:
        return 'pcr'
    if 'prolaps' in low:
        return 'iris_prolapse'
    if step == '07' and 'attempt' in low:
        return 'lens_reinsert'
    if re.search(r'within (1|one|the same|same) step', low):
        return 'merged_steps'
    if step == '10':
        if 'blade' in low:
            return 'conj_blade'
        if 'subconj' in low:
            return 'subconj_injection'
        if 'cannula' in low:
            return 'hydration_cannula'
        return 'non_cataract'
    if step == '06' and 'remnant' in low:
        return 'cortical_extra'
    return DEFAULT_CAT.get(step, 'other')


def extract():
    vids = {f: os.path.join(d, f) for d in VIDEO_DIRS if os.path.isdir(d) for f in os.listdir(d)}
    out = []
    for path in sorted(glob.glob(os.path.join(ANN_DIR, 'bundle*', 'case_*.txt'))):
        case = os.path.basename(path)[:-4]
        rows, segs = read_case(path)
        comments = []
        for t, code, text in rows:
            step, kind = code[:2], code[2]
            if kind == '2' or (step in DEVICES and kind == '0'):
                comments.append(dict(time=t, code=code, step=step, text=text, category=categorize(step, kind, text)))
        for c in comments:
            same = [d for d in comments if d['category'] == c['category']]
            inside = [s for s in segs if s['start'] <= c['time'] <= s['end']]
            act = inside[0] if inside else None
            earlier = [s for s in segs if s['step'] == c['step'] and s['end'] <= c['time'] - MARGIN]
            out.append(dict(
                key=str(len(out)), case=case, bundle=os.path.basename(os.path.dirname(path)),
                has_video=case + '.mp4' in vids, video=vids.get(case + '.mp4'),
                time=c['time'], code=c['code'], event_step=STEPS.get(c['step'], DEVICES.get(c['step'], c['step'])),
                text=c['text'], category=c['category'],
                occurrence=same.index(c) + 1, occurrences=len(same),
                active=act and dict(name=act['name'], start=act['start'], end=act['end'],
                                    margin=round(min(c['time'] - act['start'], act['end'] - c['time']), 2)),
                event_step_done_before=bool(earlier),
                same_active=sum(1 for d in comments if any(s is act for s in segs if s['start'] <= d['time'] <= s['end']))
                if act else 0,
                other_categories=sorted({d['category'] for d in comments} - {c['category']}),
                segments=segs, video_comments=[dict(time=d['time'], step=STEPS.get(d['step'], DEVICES.get(d['step'])),
                                                    text=d['text'] or EVENT_TEXT(d['category']), category=d['category'])
                                for d in comments]))
    return out


def EVENT_TEXT(cat):
    if cat in EVENTS:
        return EVENTS[cat][0].lower()
    if cat.startswith('device_'):
        return DEVICES[cat[-2:]] + ' used'
    return cat.replace('_', ' ')


# ---------------------------------------------------------------- allowed question types and gold answers

def step_label(segs, seg):
    """'OVD removal', or 'the second viscoelastic injection' when the step happens more than once."""
    same = [s for s in segs if s['name'] == seg['name']]
    if len(same) == 1:
        return seg['name']
    return f'the {ORDINALS[same.index(seg)]} {seg["name"]}'


def anchor(c):
    """The moment the stage-1 question points to: (description, window start, window end), or None.

    Inside a step (at least MARGIN s from its ends): that step. Otherwise the stretch between the last step that ended
    more than MARGIN s before the comment and the first step that starts more than MARGIN s after it, so a boundary
    that is a few seconds off cannot move the comment out of the window."""
    t, cat = c['time'], c['category']
    # OVD removal is never named in a question (it gives the answer away: lens repositioning nearly always happens
    # there), so it is not used to say when; the moment is given by the steps around it.
    segs = [s for s in c['segments'] if s['name'] not in UNNAMED_STEPS]
    if cat == 'starts_mid':
        return 'the very beginning of the video', -1e9, segs[0]['end'] if segs else 1e9
    if cat == 'ends_early':
        return 'the very end of the video', segs[-1]['start'] if segs else -1e9, 1e9
    act = c['active']
    if act and act['margin'] >= MARGIN and act['name'] not in UNNAMED_STEPS:
        seg = next(s for s in segs if s['start'] == act['start'] and s['name'] == act['name'])
        return f'during {step_label(segs, seg)}', seg['start'], seg['end']
    prev = [s for s in segs if s['end'] < t - MARGIN]
    nxt = [s for s in segs if s['start'] > t + MARGIN]
    prev = max(prev, key=lambda s: s['end']) if prev else None
    nxt = min(nxt, key=lambda s: s['start']) if nxt else None
    if prev and nxt:
        return (f'after {step_label(segs, prev)} has ended and before {step_label(segs, nxt)} begins',
                prev['end'], nxt['start'])
    if nxt:
        return f'before {step_label(segs, nxt)} begins', -1e9, nxt['start']
    if prev:
        return f'after {step_label(segs, prev)} has ended', prev['end'], 1e9
    return None


UNNAMED_STEPS = {'OVD removal'}
NAMES_UNNAMED_RE = re.compile(r'\bovd\b|\b(viscoelastic|visco|healon)\b[^?,.]{0,25}\b(remov|aspirat|clear|suction|'
                              r'wash|evacuat)\w*|\b(remov|aspirat|clear|suction|wash|evacuat)\w*\b[^?,.]{0,25}'
                              r'\b(viscoelastic|visco|healon)\b', re.I)
ARTIFACTS = ('starts_mid', 'ends_early', 'not_recorded', 'step_absent')   # not an event at a moment of the surgery


def comment_type(c):
    """Stage 1: {'comment': gold}. Every comment gets one; when a plain "what happened here" would have more than one
    answer, the gold says how the question must be narrowed (ordinal, own step, device moment, recording)."""
    cat = c['category']
    if cat in ARTIFACTS and re.search(r'wound|closure', c['text'], re.I):
        c = dict(c, event_step='wound closure')
    if cat in ARTIFACTS:
        seen = {'side incision': r'|blade|knife|incision', 'main incision': r'|keratome|blade|knife|incision',
                'wound closure': r'|wound|closure|hydrat|repair|sutur', 'capsulorhexis': r'|cystotome|capsul'}
        rules = ([STEP_RE[c['event_step']] + seen.get(c['event_step'], '')] if c['event_step'] in STEP_RE
                 else [r'.'])
        canon = {'starts_mid': f'The {c["event_step"]} is already in progress when the video begins',
                 'ends_early': f'The {c["event_step"]} is still in progress when the video ends',
                 'not_recorded': f'The {c["event_step"]} is not shown in the video',
                 'step_absent': f'The {c["event_step"]} was not performed (it is not in the video)'}[cat]
    elif cat in COMMENT_ANSWERS:
        canon, rules = COMMENT_ANSWERS[cat]
    else:   # no fixed answer rule for this category
        return {}
    a = anchor(c)
    if a is None:
        return {}
    desc, lo, hi = a
    gold = dict(answer=c['text'] or canon, canonical=canon, rules=rules, anchor=desc,
                window=[round(max(lo, 0), 2), round(hi, 2) if hi < 1e8 else None])
    if cat in ARTIFACTS:
        gold['note'] = 'absent' if cat == 'step_absent' else 'recording'
        return {'comment': gold}
    if cat == 'merged_steps':
        gold['note'] = 'merged'
    if cat != 'pcr' and any(s['name'] == c['event_step'] and s['start'] - MARGIN <= c['time'] <= s['end'] + MARGIN
                            for s in c['segments']):
        gold['note'] = 'own_step'      # e.g. a second lens insertion attempt during lens insertion
    if cat.startswith('device_'):
        gold['note'] = 'device'
    # Other kinds of events in the same window: the question must say which one (by order in the window).
    evs = sorted((e['time'], e['category']) for e in c['video_comments']
                 if lo <= e['time'] <= hi and e['category'] not in ARTIFACTS)
    groups = []
    for t, k in evs:
        if not groups or groups[-1][1] != k:
            groups.append([t, k, [t]])
        else:
            groups[-1][2].append(t)
    if len(groups) > 1:
        # Other kinds of events in the same window: the question locates this one by the noted event right before
        # or after it (never the answer itself), which a viewer can see and the blind check can verify.
        idx = next(n for n, g in enumerate(groups) if c['time'] in g[2])
        if idx > 0:
            gold['after_event'] = answer_text(groups[idx - 1][1])
            gold['after_cat'] = groups[idx - 1][1]
        if idx < len(groups) - 1:
            gold['before_event'] = answer_text(groups[idx + 1][1])
            gold['before_cat'] = groups[idx + 1][1]
    return {'comment': gold}


def answer_text(cat):
    """Plain wording of an event of this category, used to name a neighbouring event in a question."""
    if cat == 'ovd_extra':   # named without "viscoelastic removal" (never in a question)
        return 'The irrigation-aspiration handpiece was put back in the eye'
    if cat in COMMENT_ANSWERS:
        return COMMENT_ANSWERS[cat][0]
    return EVENT_TEXT(cat)


def allowed_types(c):
    """{type: gold} for the question types with exactly one answer for this comment."""
    if STAGE == 1:
        return comment_type(c)
    cat, act, types = c['category'], c['active'], {}
    if cat == 'starts_mid':
        types['not_shown'] = dict(answer='no', about=f'the beginning of the {c["event_step"]}')
        return types
    if cat == 'ends_early':
        types['not_shown'] = dict(answer='no', about=f'the end of the {c["event_step"]}')
        return types
    if cat == 'not_recorded':
        types['not_shown'] = dict(answer='no', about=f'the {c["event_step"]}')
        return types
    safe_inside = act is not None and act['margin'] >= MARGIN and act['name'] != STEPS['10']
    if safe_inside:
        types['during_step'] = dict(answer=act['name'])
    # A return to an earlier step: that step had already ended, and the event is inside a different step in which
    # nothing else unusual was noted (otherwise "which step did they go back to" has more than one answer).
    if (cat in DEFAULT_CAT.values() and cat not in ('wound_extra',) and c['event_step_done_before'] and safe_inside
            and act['name'] != c['event_step'] and c['same_active'] == 1):
        types['revisited_step'] = dict(answer=c['event_step'], during=act['name'])
    # A distractor must be false: not another event noted in this video, and not the step itself
    # ("more viscoelastic was removed" is true of any moment of OVD removal).
    own = {k for s, k in DEFAULT_CAT.items() if act and STEPS[s] == act['name']}
    pool = [k for k in STANDARD if k != cat and k not in c['other_categories'] and k not in own]
    if ALLOW_OPTIONS and cat in STANDARD and safe_inside and c['same_active'] == 1 and len(pool) >= 3:
        rng = random.Random(f'{SEED}-{c["key"]}')
        opts = rng.sample(pool, 3) + [cat]
        rng.shuffle(opts)
        letters = 'ABCD'
        types['what_happened'] = dict(answer=letters[opts.index(cat)], during=act['name'],
                                      options={letters[i]: EVENTS[o][0] for i, o in enumerate(opts)})
    if cat != 'other':
        types['when'] = dict(answer=round(c['time'], 2), tolerance=TIME_TOL)
    return types


def describe(c):
    """Facts GPT gets for the question; everything here comes from the annotation file."""
    occ = (f'This kind of event happens {c["occurrences"]} times in the video; this is occurrence number '
           f'{c["occurrence"]} (the question MUST then say which one, e.g. "the {ORDINALS[c["occurrence"] - 1]} time").'
           if c['occurrences'] > 1 else 'This kind of event happens once in the video.')
    act = (f'{c["active"]["name"]} ({c["active"]["start"]:.1f}-{c["active"]["end"]:.1f} s)' if c['active']
           else 'none: it is between two steps')
    return '\n'.join([
        f'Event: {EVENT_TEXT(c["category"])}.',
        f'Annotator\'s words: "{c["text"]}"' if c['text'] else 'Annotator\'s words: (none, only the event code)',
        f'The event belongs to the step: {c["event_step"]}.',
        f'Time of the event: {c["time"]:.1f} s.',
        f'Step being performed at that time: {act}.',
        *([occ] if STAGE == 2 else []),
        'All steps of this video, in order: ' + '; '.join(
            f'{s["name"]} {s["start"]:.1f}-{s["end"]:.1f} s' for s in c['segments']) + '.',
    ])


def type_block(types):
    lines = []
    for t, g in types.items():
        extra = ''
        if 'during' in g:
            extra = f' The question should say it happened during {g["during"]}.'
        if t == 'what_happened':
            extra += ' Options (added by the script, do not write them): ' + '; '.join(
                f'{k}. {v}' for k, v in g['options'].items())
        if t == 'not_shown':
            extra = f' Ask whether the video shows {g["about"]}.'
        if t == 'comment':
            extra = (f' Canonical answer: {g["canonical"]}. The question must point to this moment: {g["anchor"]}.'
                     f' Never mention OVD removal or removing viscoelastic, not even as a landmark. If the moment '
                     f'spans more than one step, ask what unusual thing the surgeon did there. Prefer the plain form '
                     f'("Between X and Y, what unusual thing did the surgeon do?"): it is the only noted event there '
                     f'unless a neighbouring event is given below. Add a visual cue only if it is needed, since the '
                     f'cue itself cannot be checked against the record.')
            note = g.get('note')
            if note == 'recording':
                extra += (' This is about the recording, not a surgical event: ask which step is underway (or not '
                          'shown) at that point of the recording. Do not call it unusual.')
            elif note == 'absent':
                extra += (' The step was not performed or is not in the video: ask which step is missing between '
                          'the steps around it (name those neighbouring steps), without naming the missing one.')
            elif note == 'merged':
                extra += (' Two steps were done as one: ask what was unusual about how the steps around that point '
                          'were carried out, without saying they were combined, merged or done together.')
            elif note == 'own_step':
                extra += (' The event happens within the step it belongs to: ask what else (unusual) happened '
                          'during that step, without describing it or saying what kind of thing it was. It may not be '
                          'an action of the surgeon (e.g. a rupture); then ask what happened.')
            else:
                extra += (' Ask what the surgeon did there (or, if the event is not an action of the surgeon, such as '
                          'a rupture, a prolapse or a pause, what happened there), without describing it and without '
                          'hinting at its kind '
                          '(no "repeat", "again", "complication", "device", "dye", "incision", "lens", "adjust" or '
                          'similar). If the moment is a step, ask what else the surgeon did besides that step '
                          'itself.')
            if note == 'device':
                extra += (' Ask what the surgeon did at that moment (not what is in the eye, since a device stays in '
                          'the eye once placed), without saying it was a device, dye or instrument.')
            if g.get('after_event') or g.get('before_event'):
                near = ' and '.join(x for x in [
                    g.get('after_event') and f'this event happens right AFTER the event "{g["after_event"]}"',
                    g.get('before_event') and f'this event happens right BEFORE the event "{g["before_event"]}"'] if x)
                extra += (f' Other unusual actions happen in the same window, so the question MUST locate this one '
                          f'by its neighbouring event: {near}. Name that neighbouring event in the question (it is '
                          f'not the answer); do not count actions ("the third unusual action"). Do not reject: the '
                          f'neighbouring event is in the record.')
        lines.append(f'- {t}: {TYPE_HELP[t]}. Gold answer: {g["answer"]}.{extra}')
    return '\n'.join(lines)


SYSTEM = """You write questions for a agentic video question answering benchmark on cataract surgery videos. An AI agent
will get ONLY the full surgery video and your question (no timestamps, no clip, no hints). The agent can use tools to
look at the video. The gold answer is already fixed from expert annotations; you only choose the question type and
write the question so that a careful viewer of the video reaches exactly that gold answer, and no other answer.

Rules for the question:
- Refer to moments by what happens in the surgery (steps, instruments, actions, "after the lens was inserted",
  "the first time"), never by clock time. No digits at all.
- Do not reveal the answer: do not name the answer step or its synonyms, and do not list possible answers.
- One question, one answer. If the event happens more than once in the video, say which occurrence
  (first, second, ...). It must not be answerable from general knowledge of cataract surgery alone.
- Never mention annotations, annotators, comments, notes, labels, or the case number.
- Plain, clinical English, at most 40 words. Do not add an answer format; the script adds it.
- Step names used in this benchmark: {steps}.

Reply with JSON only: {{"type": "<one of the allowed types>", "question": "...", "why_unique": "<one sentence: why
the video gives exactly the gold answer>"}}. If none of the allowed types can make a clean question, reply
{{"type": "reject", "question": "", "why_unique": "<reason>"}}."""

SOLVER = """You are checking a benchmark question. Below is the complete expert annotation of one cataract surgery
video: every step with its start and end time, and every unusual event the experts noted. Treat it as the full truth
about the video. Answer the question from it alone. The step intervals say which step is being performed at any
moment; an event's action type (e.g. a lens adjustment, which is a lens insertion action) does not change the step
it happened during. If the question has no answer or more than one answer from this
annotation, say so.

Reply with JSON only: {"answer": "<your answer in the requested format>", "ambiguous": true|false,
"reason": "<one sentence>"}"""


def steps_list():
    return ', '.join(STEPS[k] for k in ['01', '02', '12', '03', '04', '05', '06', '07', '08', '09'])


def system_prompt():
    return SYSTEM.format(steps=steps_list())


def user_prompt(c, types):
    return (describe(c) + '\n\nAllowed question types for this event (pick the one that makes the best, hardest '
            'question that still has exactly the gold answer):\n' + type_block(types))


def full_question(c, qtype, question, types):
    q = question.strip()
    if qtype == 'what_happened':
        q += '\n\nOptions:\n' + '\n'.join(f'{k}. {v}' for k, v in types[qtype]['options'].items())
    fmt = FORMAT[qtype].format(steps=steps_list())
    return q + ('\n\n' + fmt if fmt else '')


def solver_prompt(c, text):
    timeline = '\n'.join(f'- {s["name"]}: {s["start"]:.1f}-{s["end"]:.1f} s' for s in c['segments'])
    events = '\n'.join(f'- at {e["time"]:.1f} s: {e["text"] or "(no text)"} [type of action: {e["step"]}]'
                       for e in c['video_comments'])
    return f'Steps:\n{timeline}\n\nNoted events:\n{events}\n\nQuestion:\n{text}'


# ---------------------------------------------------------------- checks

def norm_step(s):
    s = re.sub(r'[^a-z/ ]', ' ', str(s).lower()).strip()
    s = re.sub(r'\s+', ' ', s)
    for name in STEPS.values():
        if s == name.lower() or s in STEP_ALIASES.get(name, []):
            return name
    # e.g. "the OVD removal step"; an answer naming two different steps is wrong
    found = {name for name in STEPS.values()
             if any(re.search(r'\b' + re.escape(w.lower()) + r'\b', s) for w in [name] + STEP_ALIASES.get(name, []))}
    return found.pop() if len(found) == 1 else None


def answer_ok(qtype, gold, ans):
    a = str(ans).strip()
    if qtype in ('during_step', 'revisited_step'):
        return norm_step(a) == gold['answer']
    if qtype == 'what_happened':
        m = re.match(r'^\(?([A-D])\b', a.upper())
        return bool(m) and m.group(1) == gold['answer']
    if qtype == 'when':
        m = re.search(r'\d+(\.\d+)?', a)
        return bool(m) and abs(float(m.group()) - gold['answer']) <= gold['tolerance']
    if qtype == 'not_shown':
        return a.lower().startswith(gold['answer'])
    if qtype == 'comment':
        return all(re.search(r, a, re.I) for r in gold['rules'])
    return False


FINE_DETAIL_RE = re.compile(r'\b(left|right(?!\s+(after|before|when|as|at|then|away|once))|upper|lower|top|bottom|'
                            r'red|green|yellow|white|colou?r\w*|bubbles?|spots?|crescent|reflex|glare)\b', re.I)
COUNTING_RE = re.compile(r'\b(first|second|third|fourth|fifth|sixth|\d+(st|nd|rd|th))\s+(unusual|additional)\s+'
                         r'(action|thing|event|maneuver|manoeuvre)', re.I)


# Words that tell the agent what kind of event to look for. A question may say WHEN to look (the step, or the
# neighbouring event) and "besides the step itself", nothing about WHAT happened.
# always a hint at the answer, whatever else the question names
HINT_RE = re.compile(r'\b(again|repeat\w*|once more|twice|second time|another time|anew|re-?do\w*|complication\w*|'
                     r'problems?|went wrong|go(ne)? wrong|correct(ive|ion|ed)?|fix\w*|return\w*|went back|back to|'
                     r'revisit\w*|earlier step|previous step)\b', re.I)
# a hint too, unless it describes the neighbouring event the question is allowed to name
SOFT_HINT_RE = re.compile(r'\b(devices?|dyes?|stain\w*|placed|placement|introduc\w*|adjust\w*|resum\w*|paus\w*|'
                          r'stopp?\w*)\b', re.I)   # "maneuver" and "implantation" (a landmark) say nothing


def strip_given(q):
    """The question without the words it is allowed to use: step names (the anchor) and ordinals."""
    out = q
    for pat in STEP_RE.values():
        out = re.sub(pat, ' ', out, flags=re.I)
    return re.sub(r'\b(' + '|'.join(ORDINALS + ['last', 'final']) + r')\b', ' ', out, flags=re.I)


def comment_checks(gold, q):
    errs = []
    m = NAMES_UNNAMED_RE.search(q)
    if m:
        errs.append(f'the question must not mention OVD / viscoelastic removal ("{m.group()}"); say when by the '
                    f'steps around it (e.g. "after lens insertion and before wound closure") and ask what unusual '
                    f'thing the surgeon did there')
    if FINE_DETAIL_RE.search(q):
        errs.append(f'avoid fine visual details such as positions, colours, bubbles or spots '
                    f'("{FINE_DETAIL_RE.search(q).group()}"): they cannot be checked; use at most one coarse cue, '
                    f'e.g. an instrument entering or leaving the eye')
    if COUNTING_RE.search(q):
        errs.append('do not count actions ("the third unusual action"); locate the event by its step and its '
                    'neighbouring event')
    if gold.get('note') not in ('recording', 'absent'):
        given = strip_given(q)
        hint = HINT_RE.search(given)
        if not hint:
            soft = given
            for k in ('after_cat', 'before_cat'):   # naming the neighbouring event is allowed
                for r in COMMENT_ANSWERS.get(gold.get(k), ('', []))[1]:
                    soft = re.sub(r, ' ', soft, flags=re.I)
            hint = SOFT_HINT_RE.search(soft)
        if hint:
            errs.append(f'the question hints at what happened ("{hint.group()}"); say only when to look (the step, '
                        f'or the neighbouring event) and ask what the surgeon did there besides the step itself')
        if not (gold.get('after_event') or gold.get('before_event')):
            # no part of the answer rule may appear (e.g. "the lens" for a lens adjustment); with a neighbouring
            # event named, its words may overlap the answer's, so only the full rule is checked (above)
            rest = strip_given(q)
            for r in gold['rules']:
                m = re.search(r, rest, re.I)
                if m:
                    errs.append(f'the question hints at the answer ("{m.group()}"); do not name what was acted on')
                    break
    return errs


def check_question(c, qtype, q, types):
    errs = []
    if qtype not in types:
        return [f'type must be one of {", ".join(types)}']
    if re.search(r'\d', q):
        errs.append('the question must not contain digits')
    if LEAK_RE.search(q):
        errs.append(f'the question must not mention "{LEAK_RE.search(q).group()}"')
    if len(q.split()) > 45:
        errs.append('the question is longer than 40 words')
    low = q.lower()
    gold = types[qtype]
    if qtype in ('during_step', 'revisited_step'):
        name = gold['answer']
        for w in [name.lower()] + STEP_ALIASES.get(name, []):
            if re.search(r'\b' + re.escape(w.lower()) + r'\b', low):
                errs.append(f'the question names the answer step ("{w}")')
    if qtype == 'comment' and answer_ok('comment', gold, strip_given(q)):
        errs.append('the question already gives the answer (it describes the event itself)')
    if qtype == 'comment':
        errs += comment_checks(gold, q)
    if qtype == 'what_happened':
        pat = EVENTS[c['category']][1]
        hit = re.search(pat, low)
        # the step the event happens in may be named even if it shares a word (e.g. "OVD removal")
        during = gold['during'].lower()
        if hit and hit.group() not in during:
            errs.append(f'the question describes the correct option ("{hit.group()}")')
    if c['occurrences'] > 1 and qtype not in ('not_shown', 'comment'):
        want = ORDINALS[c['occurrence'] - 1]
        if want not in low and not (c['occurrence'] == c['occurrences'] and re.search(r'\blast\b|\bfinal\b', low)):
            errs.append(f'the event happens {c["occurrences"]} times; the question must say "{want}"'
                        + (' (or "last")' if c['occurrence'] == c['occurrences'] else ''))
    return errs


# ---------------------------------------------------------------- GPT

class GatewayError(Exception):
    def __init__(self, msg, status=None):
        super().__init__(msg)
        self.status = status


def post(body, key, timeout):
    req = urllib.request.Request(BASE_URL + RESPONSES_PATH, data=json.dumps(body).encode(), method='POST',
                                 headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json',
                                          'Accept': 'application/json',
                                          # Cloudflare blocks the default Python-urllib agent (error 1010).
                                          'User-Agent': 'python-httpx/0.27.0'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise GatewayError(f'HTTP {e.code}: {e.read().decode(errors="replace")[:500]}', e.code) from None


def output_text(resp):
    parts = [c.get('text', '') for item in resp.get('output') or [] if item.get('type') == 'message'
             for c in item.get('content') or [] if c.get('type') in ('output_text', 'text')]
    return ''.join(parts) or resp.get('output_text') or ''


def chat(messages, system, args, key, effort):
    body = {'model': args.model, 'instructions': system, 'input': messages, 'stream': False,
            'max_output_tokens': args.max_output_tokens}
    if effort != 'none':
        body['reasoning'] = {'effort': effort}
    for attempt in range(args.max_retries + 1):
        try:
            resp = post(body, key, args.timeout)
            return output_text(resp), resp.get('usage') or {}
        except GatewayError as e:
            if e.status not in RETRY_STATUS or attempt == args.max_retries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == args.max_retries:
                raise GatewayError(f'network: {e}') from None
        time.sleep(min(90, 2 ** attempt * 3) + random.random() * 3)


def parse_json(reply):
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', reply.strip())
    return json.loads(t[t.find('{'):t.rfind('}') + 1])


def add_usage(total, u):
    total['input_tokens'] += u.get('input_tokens') or 0
    total['output_tokens'] += u.get('output_tokens') or 0


def event_frames(c, half):
    """[(time_s, jpg path)] at 1 fps from half s before to half s after the comment (cached in frames/<key>/)."""
    if half <= 0:
        return []
    video = os.path.join(HERE, 'videos', c['case'] + '.mp4')
    if not os.path.exists(video):
        video = c['video']
    start = max(0, math.floor(c['time'] - half))
    out = os.path.join(FRAMES_DIR, f'{c["key"]}_{start}_{2 * half}')
    if not (os.path.isdir(out) and os.listdir(out)):
        os.makedirs(out, exist_ok=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(start), '-i', video, '-t', str(2 * half + 1),
                        '-vf', 'fps=1,scale=448:-2', '-q:v', '5', os.path.join(out, 'f_%03d.jpg')], check=True)
    files = sorted(os.listdir(out))
    return [(start + i, os.path.join(out, f)) for i, f in enumerate(files)]


def image_part(path, detail):
    with open(path, 'rb') as fh:
        b64 = base64.b64encode(fh.read()).decode()
    return {'type': 'input_image', 'image_url': f'data:image/jpeg;base64,{b64}', 'detail': detail}


def writer_content(c, types, args):
    """First message to the question writer: frames around the comment, then the facts and allowed types."""
    frames = event_frames(c, args.frames)[::args.frame_step]
    content = []
    if frames:
        content.append({'type': 'input_text', 'text': (
            f'{len(frames)} frames of the video around the event, one every {args.frame_step} s, in order. Use them '
            'only to check what the moment looks like and, if it helps, add at most ONE coarse visual cue (e.g. an '
            'instrument entering or leaving the eye). No positions (left/right/lower), colours, bubbles or spots: '
            'they cannot be checked. The frames do not change the gold answer, and the question must still not '
            'describe the event itself.')})
        for t, path in frames:
            content.append({'type': 'input_text', 'text': f't = {t} s'})
            content.append(image_part(path, args.detail))
    content.append({'type': 'input_text', 'text': user_prompt(c, types)})
    return content


def strip_images(messages):
    """Copy of the transcript for the run log, with images replaced by a marker."""
    return [dict(m, content=[p if p['type'] != 'input_image' else {'type': 'input_text', 'text': '<frame>'}
                             for p in m['content']]) if isinstance(m['content'], list) else m for m in messages]


def generate_one(c, args, key):
    types = allowed_types(c)
    if args.type:
        types = {t: g for t, g in types.items() if t == args.type}
    usage = {'input_tokens': 0, 'output_tokens': 0}
    base = dict(key=c['key'], case=c['case'], has_video=c['has_video'], category=c['category'],
                model=args.model, effort=args.effort)
    if not types:
        return dict(base, status='no_type', errors=['no question type has a single fixed answer for this comment'],
                    usage=usage)
    messages = [{'role': 'user', 'content': writer_content(c, types, args)}]
    errs, n_fix, solver = [], 0, None
    t0 = time.monotonic()
    while True:
        reply, u = chat(messages, system_prompt(), args, key, args.effort)
        add_usage(usage, u)
        messages.append({'role': 'assistant', 'content': reply})
        try:
            r = parse_json(reply)
            qtype, q = r.get('type'), (r.get('question') or '').strip()
        except (ValueError, json.JSONDecodeError) as e:
            r, qtype, q = {}, None, ''
            errs = [f'reply was not valid JSON: {e}']
        else:
            if qtype == 'reject':
                return dict(base, status='rejected', errors=[r.get('why_unique', '')], usage=usage,
                            latency_s=round(time.monotonic() - t0, 1), transcript=strip_images(messages))
            errs = check_question(c, qtype, q, types)
            solver = None
            if not errs:
                text = full_question(c, qtype, q, types)
                sreply, su = chat([{'role': 'user', 'content': [{'type': 'input_text',
                                                                 'text': solver_prompt(c, text)}]}],
                                  SOLVER, args, key, args.verify_effort)
                add_usage(usage, su)
                try:
                    solver = parse_json(sreply)
                except (ValueError, json.JSONDecodeError):
                    solver = {'answer': sreply, 'ambiguous': True, 'reason': 'solver reply was not JSON'}
                if solver.get('ambiguous'):
                    errs.append(f'a reader of the full annotation found the question ambiguous: '
                                f'{solver.get("reason")}')
                elif not answer_ok(qtype, types[qtype], solver.get('answer', '')):
                    errs.append(f'a reader of the full annotation answered "{solver.get("answer")}" '
                                f'({solver.get("reason")}), not the gold answer {types[qtype]["answer"]}')
        if not errs or n_fix >= args.max_fixes:
            break
        n_fix += 1
        messages.append({'role': 'user', 'content': [{'type': 'input_text', 'text':
                         'The question failed these checks:\n' + '\n'.join(f'- {e}' for e in errs) +
                         '\nRewrite it (you may change the type). Reply with the same JSON.'}]})
    rec = dict(base, status='ok' if not errs else 'failed', errors=errs, type=qtype, question=q,
               why_unique=r.get('why_unique'), solver=solver, fixes=n_fix, usage=usage,
               latency_s=round(time.monotonic() - t0, 1), transcript=strip_images(messages))
    if qtype in types:
        rec['gold'] = types[qtype]
        rec['full_question'] = full_question(c, qtype, q, types)
    return rec


# ---------------------------------------------------------------- commands

def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def load_comments():
    if not os.path.exists(COMMENTS):
        sys.exit('run "python gen_comment_qa.py extract" first')
    return read_jsonl(COMMENTS)


def cmd_extract(args):
    cs = extract()
    with open(COMMENTS, 'w', encoding='utf-8') as f:
        for c in cs:
            f.write(json.dumps(c) + '\n')
    tcount = collections.Counter(t for c in cs for t in allowed_types(c))
    print(f'{len(cs)} comments in {len({c["case"] for c in cs})} videos -> {COMMENTS}')
    print(f'  with a local video: {sum(c["has_video"] for c in cs)}')
    print(f'  with at least one allowed question type: {sum(1 for c in cs if allowed_types(c))}')
    print('  categories:', dict(collections.Counter(c['category'] for c in cs).most_common()))
    print('  comments allowing each type:', dict(tcount))


def cmd_prompt(args):
    c = {x['key']: x for x in load_comments()}[args.key]
    types = allowed_types(c)
    print('=== SYSTEM\n' + system_prompt() + '\n\n=== USER\n' + user_prompt(c, types))


def cmd_generate(args):
    key = os.environ.get('GPT_ASTRA_KEY')
    if not key:
        sys.exit('set GPT_ASTRA_KEY first')
    cs = load_comments()
    if args.video_only:
        cs = [c for c in cs if c['has_video']]
    if args.keys:
        wanted = set(args.keys.split(','))
        cs = [c for c in cs if c['key'] in wanted]
    cs = cs[:args.limit]
    prev = {r['key']: r for r in read_jsonl(args.out)}
    done = {k for k, r in prev.items() if r['status'] in ('ok', 'no_type')}   # failed / rejected are retried
    if args.redo:   # regenerate these keys even if they are ok (e.g. after a rule change)
        done -= set(args.keys.split(',')) if args.keys else set(done)
    if args.stale:  # regenerate ok questions that fail the current checks or whose moment changed
        cmap = {c['key']: c for c in cs}
        for k in list(done):
            r, c = prev[k], cmap.get(k)
            if c is None or r['status'] != 'ok':
                continue
            types = allowed_types(c)
            new = types.get(r.get('type')) or {}
            moved = any((r.get('gold') or {}).get(f) != new.get(f) for f in ('anchor', 'after_event', 'before_event'))
            if moved or not new or check_question(c, r['type'], r.get('question') or '', types):
                done.discard(k)
    todo = [c for c in cs if c['key'] not in done]
    print(f'{len(cs)} comments, {len(cs) - len(todo)} done, {len(todo)} to run -> {args.out}', file=sys.stderr)

    def work(c):
        try:
            return generate_one(c, args, key)
        except Exception as e:   # keep going; the comment is retried on the next run
            return dict(key=c['key'], case=c['case'], status='error', errors=[repr(e)],
                        usage={'input_tokens': 0, 'output_tokens': 0})

    with cf.ThreadPoolExecutor(args.concurrency) as ex, open(args.out, 'a', encoding='utf-8') as f:
        for i, rec in enumerate(ex.map(work, todo), 1):
            f.write(json.dumps(rec) + '\n')
            f.flush()
            print(f'[{i}/{len(todo)}] {rec["key"]} {rec["case"]} {rec["status"]} {rec.get("type", "")} '
                  f'{rec.get("question", "")[:90]}', file=sys.stderr)
    write_readable()


def latest():
    rows = {r['key']: r for r in read_jsonl(stage_file('questions.jsonl'))}
    # drop results whose question type the current rules no longer allow for that comment
    cs = {x['key']: x for x in load_comments()}
    out = {}
    for k, r in rows.items():
        types = allowed_types(cs[k])
        if r['status'] == 'ok' and r.get('type') not in types:
            continue
        if r['status'] == 'ok' and 'rules' in (r.get('gold') or {}):
            # grade with the current answer rules (the answer text itself never changes)
            r = dict(r, gold=dict(r['gold'], rules=types[r['type']]['rules']))
        out[k] = r
    return out


def cmd_show(args):
    r = latest().get(args.key)
    c = {x['key']: x for x in load_comments()}[args.key]
    print(describe(c))
    print('\nallowed:', json.dumps(allowed_types(c)))
    if not r:
        print('\n(not generated yet)')
        return
    print(f'\nstatus: {r["status"]}  type: {r.get("type")}  fixes: {r.get("fixes")}  errors: {r.get("errors")}')
    print('\n' + (r.get('full_question') or r.get('question') or ''))
    print('\ngold:', json.dumps(r.get('gold')))
    print('solver:', json.dumps(r.get('solver')))
    if args.raw:
        for m in r.get('transcript', []):
            print(f'\n--- {m["role"]}\n' + (m['content'] if isinstance(m['content'], str) else ' '.join(
                p['text'] for p in m['content'] if p['type'] == 'input_text' and p['text'] != '<frame>')))


def cmd_stats(args):
    rows = list(latest().values())
    if not rows:
        sys.exit('nothing generated yet')
    print('status:', dict(collections.Counter(r['status'] for r in rows)))
    ok = [r for r in rows if r['status'] == 'ok']
    print('ok by type:', dict(collections.Counter(r['type'] for r in ok)))
    print('ok by category:', dict(collections.Counter(r['category'] for r in ok)))
    print('ok with a local video:', sum(r.get('has_video', False) for r in ok))
    u = {'input_tokens': sum(r['usage']['input_tokens'] for r in rows),
         'output_tokens': sum(r['usage']['output_tokens'] for r in rows)}
    cost = (u['input_tokens'] * PRICE_IN + u['output_tokens'] * PRICE_OUT) / 1e6
    print(f'tokens: {u["input_tokens"]:,} in, {u["output_tokens"]:,} out; about ${cost:.2f} '
          f'(${cost / len(rows):.3f} per comment)')
    bad = [r for r in rows if r['status'] not in ('ok',)]
    for r in bad[:args.n]:
        print(f'  {r["key"]} {r["case"]} {r["status"]}: {"; ".join(r.get("errors") or [])[:200]}')


def write_readable(path=None):
    """questions_readable.json: per comment, the question, the gold answer and where it came from (latest attempt)."""
    path = path or stage_file('questions_readable.json')
    cs = {x['key']: x for x in load_comments()}
    out = []
    for r in sorted(latest().values(), key=lambda r: int(r['key'])):
        c, g = cs[r['key']], r.get('gold') or {}
        item = dict(key=r['key'], status=r['status'], case=r['case'],
                    video=f'videos/{r["case"]}.mp4', type=r.get('type'), category=r['category'],
                    question=r.get('full_question') or r.get('question') or None,
                    answer=g.get('answer'))
        if 'tolerance' in g:
            item['tolerance_s'] = g['tolerance']
        if 'options' in g:
            item['options'] = g['options']
        if 'canonical' in g:
            item['answer_canonical'] = g['canonical']
            item['points_to'] = g['anchor']
        item['source_comment'] = dict(time_s=c['time'], code=c['code'], text=c['text'], event_step=c['event_step'],
                                      step_at_that_time=(c['active'] or {}).get('name'))
        item['blind_check'] = r.get('solver')
        if r['status'] != 'ok':
            item['errors'] = r.get('errors')
        out.append(item)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f'{len(out)} items ({sum(i["status"] == "ok" for i in out)} ok) -> {path}', file=sys.stderr)


def cmd_dump(args):
    write_readable()


BLIND_SYSTEM = """You answer questions about cataract surgery videos, but you cannot see the video: you only get the
question. Use what you know about cataract surgery to give your single best guess. Never refuse and never say you
cannot see the video. Reply with JSON only: {"answer": "<your best guess, a few words>"}"""


def cmd_baseline(args):
    """Question-only baseline: GPT gets each question without the video and guesses; graded with the same rules."""
    key = os.environ.get('GPT_ASTRA_KEY')
    if not key:
        sys.exit('set GPT_ASTRA_KEY first')
    out = stage_file('baseline_text_only.jsonl')
    rows = sorted((r for r in latest().values() if r['status'] == 'ok'), key=lambda r: int(r['key']))
    if args.keys:
        rows = [r for r in rows if r['key'] in set(args.keys.split(','))]
    rows = rows[:args.limit]
    current = {r['key']: r['full_question'] for r in rows}
    # re-ask a question that was rewritten since its baseline answer
    done = {r['key'] for r in read_jsonl(out) if r.get('answer') is not None and r.get('question') == current.get(r['key'])}
    todo = [r for r in rows if r['key'] not in done]
    print(f'{len(rows)} questions, {len(rows) - len(todo)} done, {len(todo)} to run -> {out}', file=sys.stderr)

    def work(r):
        try:
            reply, u = chat([{'role': 'user', 'content': [{'type': 'input_text', 'text': r['full_question']}]}],
                            BLIND_SYSTEM, args, key, args.effort)
            try:
                ans = parse_json(reply).get('answer', '')
            except (ValueError, json.JSONDecodeError):
                ans = reply.strip()
            return dict(key=r['key'], case=r['case'], category=r['category'], anchor=r['gold'].get('anchor'),
                        question=r['full_question'], gold=r['gold']['answer'], answer=ans,
                        correct=answer_ok(r['type'], r['gold'], ans), usage=u, model=args.model, effort=args.effort)
        except Exception as e:   # retried on the next run
            return dict(key=r['key'], answer=None, error=repr(e), usage={})

    with cf.ThreadPoolExecutor(args.concurrency) as ex, open(out, 'a', encoding='utf-8') as f:
        for i, rec in enumerate(ex.map(work, todo), 1):
            f.write(json.dumps(rec) + '\n')
            f.flush()
            print(f'[{i}/{len(todo)}] {rec["key"]} {"OK " if rec.get("correct") else "-- "} {str(rec["answer"])[:70]}',
                  file=sys.stderr)
    baseline_report(out)


def baseline_report(out):
    cur = {r['key']: r for r in latest().values() if r['status'] == 'ok'}
    rows = [dict(r, correct=answer_ok(cur[r['key']]['type'], cur[r['key']]['gold'], r['answer']))   # current rules
            for r in {r['key']: r for r in read_jsonl(out) if r.get('answer') is not None}.values()
            if r['key'] in cur and r.get('question') == cur[r['key']]['full_question']]   # current wording only
    if not rows:
        return
    acc = lambda rs: f'{sum(r["correct"] for r in rs)}/{len(rs)} = {100 * sum(r["correct"] for r in rs) / len(rs):.1f}%'
    rec_cats = ('starts_mid', 'ends_early', 'not_recorded', 'step_absent')
    print(f'\nquestion-only accuracy (no video): {acc(rows)}')
    print(f'  without recording/absent notes: {acc([r for r in rows if r["category"] not in rec_cats])}')
    print(f'  lens repositioning: {acc([r for r in rows if r["category"] == "lens_adjust"])}'
          f'   all other events: {acc([r for r in rows if r["category"] != "lens_adjust"])}')
    by = collections.defaultdict(list)
    for r in rows:
        by[r['category']].append(r)
    print('  by event:')
    for k, rs in sorted(by.items(), key=lambda x: -len(x[1])):
        print(f'    {k:22s} {acc(rs)}')
    u = [r['usage'] for r in rows]
    cost = (sum(x.get('input_tokens') or 0 for x in u) * PRICE_IN + sum(x.get('output_tokens') or 0 for x in u)
            * PRICE_OUT) / 1e6
    print(f'  cost about ${cost:.2f}')
    summary = dict(overall=acc(rows), by_event={k: acc(rs) for k, rs in by.items()})
    with open(out.replace('.jsonl', '_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)


def cmd_export(args):
    rows = [r for r in latest().values() if r['status'] == 'ok' and (r.get('has_video') or args.include_missing)]
    rows.sort(key=lambda r: int(r['key']))
    tools = json.load(open(TOOL_SOURCE))['0']['tools'] if os.path.exists(TOOL_SOURCE) else []
    data = {}
    for i, r in enumerate(rows):
        video = f'videos/{r["case"]}.mp4'     # copies of the cat-1k videos, in this folder
        if not os.path.exists(os.path.join(HERE, video)):
            print(f'warning: {video} is missing (copy it from one of {VIDEO_DIRS})', file=sys.stderr)
        g = r['gold']
        if r['type'] == 'when':
            gt = {'number': g['answer'], 'tolerance': g['tolerance']}
        elif r['type'] == 'what_happened':
            gt = {'whitelist': [[g['answer']]], 'blacklist': [[k] for k in g['options'] if k != g['answer']]}
        elif r['type'] == 'comment':
            # graded by rules: the answer must match every regex (case-insensitive)
            gt = {'comment': g['answer'], 'canonical': g['canonical'], 'rules': g['rules']}
        elif r['type'] == 'not_shown':
            gt = {'whitelist': [['no']], 'blacklist': [['yes']]}
        else:
            gt = {'whitelist': [[g['answer'].lower()] + STEP_ALIASES.get(g['answer'], [])]}
        data[str(i)] = dict(qid=f'{r["case"]}-c{r["key"]}', type=r['type'], category=r['category'],
                            tools=tools, files=[dict(type='video', path=video)],
                            dialogs=[dict(role='user', content=r['full_question']),
                                     dict(role='assistant', content=str(g['answer']))],
                            gt_answer=gt)
    with open(stage_file('dataset.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
    with open(stage_file('questions.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['index', 'comment_key', 'case', 'type', 'category', 'question', 'gold', 'source_comment'])
        cs = {x['key']: x for x in load_comments()}
        for i, r in enumerate(rows):
            c = cs[r['key']]
            w.writerow([i, r['key'], r['case'], r['type'], r['category'], r['full_question'],
                        json.dumps(r['gold']['answer']), f'{c["time"]:.1f}s {c["code"]} {c["text"]}'])
    print(f'{len(data)} questions -> {stage_file("dataset.json")}, {stage_file("questions.csv")}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', type=int, default=1, choices=[1, 2],
                    help='1: the answer is the comment itself (default); 2: step-name / time / yes-no answers')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('extract')
    sub.add_parser('prompt').add_argument('key')
    g = sub.add_parser('generate')
    g.add_argument('--model', default='gpt-6-astra')
    g.add_argument('--effort', default='medium', choices=['none', 'low', 'medium', 'high', 'xhigh'])
    g.add_argument('--verify-effort', default='low', choices=['none', 'low', 'medium', 'high', 'xhigh'])
    g.add_argument('--frames', type=int, default=10,
                   help='frames from this many seconds before to after the comment, 1 fps, for the writer (0: none)')
    g.add_argument('--frame-step', type=int, default=2, help='use every Nth second of the frames (default 2)')
    g.add_argument('--detail', default='low', choices=['low', 'high', 'auto'], help='image detail for the frames')
    g.add_argument('--limit', type=int)
    g.add_argument('--keys', help='comma-separated comment keys')
    g.add_argument('--redo', action='store_true', help='regenerate --keys even if they are already ok')
    g.add_argument('--stale', action='store_true',
                   help='regenerate ok questions that fail the current checks or whose moment changed')
    g.add_argument('--type', choices=list(TYPE_HELP), help='only allow this question type')
    g.add_argument('--video-only', action='store_true', help='skip comments whose video is not in cat-1k/')
    g.add_argument('--max-fixes', type=int, default=2)
    g.add_argument('--concurrency', type=int, default=4)
    g.add_argument('--timeout', type=float, default=600)
    g.add_argument('--max-retries', type=int, default=5)
    g.add_argument('--max-output-tokens', type=int, default=8000)
    g.add_argument('--out', help='default: questions.jsonl (questions_stage2.jsonl with --stage 2)')
    s = sub.add_parser('show')
    s.add_argument('key')
    s.add_argument('--raw', action='store_true')
    sub.add_parser('stats').add_argument('-n', type=int, default=20)
    sub.add_parser('dump', help='write questions_readable.json')
    b = sub.add_parser('baseline', help='question-only baseline: GPT answers without the video')
    b.add_argument('--model', default='gpt-6-astra')
    b.add_argument('--effort', default='low', choices=['none', 'low', 'medium', 'high', 'xhigh'])
    b.add_argument('--keys')
    b.add_argument('--limit', type=int)
    b.add_argument('--concurrency', type=int, default=8)
    b.add_argument('--timeout', type=float, default=300)
    b.add_argument('--max-retries', type=int, default=5)
    b.add_argument('--max-output-tokens', type=int, default=4000)
    e = sub.add_parser('export')
    e.add_argument('--include-missing', action='store_true', help='also export questions on videos not in videos/')
    args = ap.parse_args()
    global STAGE
    STAGE = args.stage
    if getattr(args, 'out', 'x') is None:
        args.out = stage_file('questions.jsonl')
    dict(extract=cmd_extract, prompt=cmd_prompt, generate=cmd_generate, show=cmd_show, stats=cmd_stats, dump=cmd_dump, baseline=cmd_baseline,
         export=cmd_export)[args.cmd](args)


if __name__ == '__main__':
    main()
