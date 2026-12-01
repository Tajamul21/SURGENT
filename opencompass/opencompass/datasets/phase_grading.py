"""Answer grading for the phase_timeline and phase_comment questions of Final_CVPR_clean (no LLM judge).

Ported unchanged from the scripts that built the questions (data_old/phase_timeline_qa/gen_timeline_qa.py `grade`,
data_old/phase_comment_qa/gen_comment_qa.py `norm_step` / `answer_ok`), so a question is graded by the rule it was built with:
  phase_timeline  gt_answer {kind, answer, tolerance, ...}; kind is step / choice / interval / number / time / count
                  step      the step named in the answer (synonyms ok) is the gold step
                  choice    the option named FIRST in the answer is the gold option
                  interval  the first two numbers are within `tolerance` s of [start, end]
                  number    the first number is within `tolerance` of the gold (seconds or percent); "2:05" = 125 s
                  time      the first number is within `tolerance` s of the gold time
                  count     the first number (or a number word) equals the gold count
  phase_comment   gt_answer {comment, canonical, rules}; correct if the answer matches EVERY regex in `rules` (case-insensitive)
"""
import re

STEPS = {'01': 'side incision', '02': 'main incision', '12': 'viscoelastic injection', '03': 'capsulorhexis',
         '04': 'hydrodissection', '05': 'phacoemulsification', '06': 'cortical removal', '07': 'lens insertion',
         '08': 'OVD removal', '09': 'wound closure', '10': 'not cataract surgery'}
STEP_ALIASES = {'side incision': ['paracentesis'], 'viscoelastic injection': ['visco injection', 'ovd injection'],
                'phacoemulsification': ['phaco'],
                'cortical removal': ['irrigation/aspiration', 'irrigation and aspiration', 'cortex removal',
                                     'cortical cleanup'],
                'lens insertion': ['iol insertion', 'lens implantation', 'iol implantation'],
                'OVD removal': ['viscoelastic removal', 'visco removal', 'ovd aspiration'],
                'wound closure': ['wound hydration', 'stromal hydration', 'hydration'],
                'capsulorhexis': ['rhexis', 'ccc'], 'main incision': ['clear corneal incision']}
STEP_RE = {name: r'\b(' + '|'.join(re.escape(w.lower()) for w in [name] + STEP_ALIASES.get(name, [])) + r')\b'
           for name in STEPS.values()}
NUM_WORDS = {'once': 1, 'one': 1, 'twice': 2, 'two': 2, 'three': 3, 'thrice': 3, 'four': 4, 'five': 5, 'six': 6}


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


def numbers(text):
    """Numbers in an answer, in order; "2:05" is read as 125 s."""
    out = []
    for m in re.finditer(r'(\d+):([0-5]\d)(?:\.\d+)?|\d+(?:\.\d+)?', str(text)):
        out.append(int(m.group(1)) * 60 + int(m.group(2)) if m.group(1) else float(m.group()))
    return out


def grade_timeline(gold, ans):
    a = str(ans or '').strip()
    k = gold['kind']
    if k == 'step':
        return norm_step(a) == gold['answer']
    if k == 'choice':
        # the option named first in the answer is the choice; with the same step in both options, the ordinal
        # ("the second viscoelastic injection") must be there too
        def first_pos(opt):
            name = next((n for n in STEPS.values() if re.search(STEP_RE[n], opt, re.I)), None)
            m = re.search(STEP_RE[name], a, re.I) if name else None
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


def grade_comment(gold, ans):
    a = str(ans or '').strip()
    return all(re.search(r, a, re.I) for r in gold['rules'])


def grade_phase(gold, ans):
    """True / False for a phase_timeline ({kind, ...}) or phase_comment ({rules, ...}) gold answer."""
    return grade_timeline(gold, ans) if 'kind' in gold else grade_comment(gold, ans)
