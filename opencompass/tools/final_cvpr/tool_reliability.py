"""How accurate are the surgical tools on cataract video? (read-only; run from opencompass/)

  python tools/final_cvpr/tool_reliability.py            -> outputs/final_run/TOOL_RELIABILITY.txt

Ground truth = the clinician step annotations of the Cataract-1K videos (data_old/annotations/done/bundle*/case_XXXX.txt,
1 s resolution; lines "time  CODE  note", CODE = 2-digit step + 0 start / 1 end / 2 event note).
Tool outputs = every real tool call that returned an output, from
  (a) the end-to-end runs of all models (outputs/final_run/<model>/end*/...), and
  (b) the gold (verified) trajectories of the dataset, ONLY as a sanity check: their tool outputs were WRITTEN by GPT-6 Astra
      from the annotated timeline (data_old/phase_trajectories, rhexis_trajectories READMEs), not produced by the tools
      (except Calculator, KeyFrame, PubMedSearch, GoogleSearch). They show what a correct tool would return; every
      tool-accuracy number below is from (a), the real tool executions.
The tools are deterministic given the window (temperature 0), so each call is one sample of the tool's behaviour on that window.

Measured:
  PhaseRecognition       per-second label vs the annotated step (the tool's 11 Cataract-101-style labels mapped to the steps)
  TemporalGrounding /    calls whose query names a surgical step: precision (share of returned seconds inside the step),
  EventDetection         recall (share of the step's seconds in the window that were returned), hit / miss / false alarm
  EventDetection         complication queries (rupture / prolapse / bleeding) vs the annotators' event notes
Not measurable here (no ground truth for the frames the tools saw): InstrumentDetection, AnatomySegmentation, Measure,
VideoDescription, ImageDescription, RegionAttributeDescription, MotionAnalysis, ToolTracking.
"""
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, 'tools/final_cvpr')
sys.path.insert(0, '.')
import make_report as MR  # noqa: E402

ANN = Path('data_old/annotations/done')
DATA = Path('data/Final_CVPR_clean/all')
OUT = Path('outputs/final_run/TOOL_RELIABILITY.txt')
BAD = {'case_2370': 'annotation file is a copy of case_2361', 'case_2901': 'annotation stops after cortical removal',
       'case_2645': 'no OVD removal / closure annotated', 'case_2677': 'no OVD removal / closure annotated',
       'case_2964': 'no closure annotated'}
STEP2PHASE = {'01': 'Incision', '02': 'Incision', '12': 'Viscous agent injection', '03': 'Rhexis', '04': 'Hydrodissection',
              '05': 'Phacoemulsification', '06': 'Irrigation and aspiration', '07': 'Lens implant setting-up',
              '08': 'Viscous agent removal', '09': 'Tonifying and antibiotics', '13': 'Tonifying and antibiotics'}
PHASES = ['Incision', 'Viscous agent injection', 'Rhexis', 'Hydrodissection', 'Phacoemulsification', 'Irrigation and aspiration',
          'Lens implant setting-up', 'Viscous agent removal', 'Tonifying and antibiotics', 'Idle']
PRED_ALIAS = {'Capsule polishing': 'Irrigation and aspiration'}     # Cataract-1K's cortical removal includes polishing
QUERY_STEP = [   # query keywords -> annotated step (first match wins; 'injection' before 'removal' for viscoelastic)
    (r'capsulorhexis|\brhexis\b|\bccc\b|capsular flap|tear(ing)? (of )?the (anterior )?capsule', '03'),
    (r'hydrodissection|hydro-dissection', '04'),
    (r'phaco|phacoemulsif|nucleus (is )?(removed|emulsified|sculpt)|nuclear (fragment|removal)', '05'),
    (r'cortical|cortex|irrigation.{0,5}aspiration|\bi/a\b', '06'),
    (r'(lens|iol)\b.{0,30}(insert|inject|implant|unfold|placed|deliver)|(insert|inject|implant)\w*.{0,20}\b(lens|iol)\b|lens injector', '07'),
    (r'(viscoelastic|ovd|viscous).{0,25}(inject|fill|instill|introduc)|(inject|instill)\w*.{0,20}(viscoelastic|ovd)', '12'),
    (r'(viscoelastic|ovd|viscous).{0,25}(remov|aspirat)|(remov|aspirat)\w*.{0,20}(viscoelastic|ovd)', '08'),
    (r'wound hydration|stromal hydration|hydrat\w* (of )?the (wound|incision)', '09'),
    (r'side.?port|paracentesis|side incision', '01'),
    (r'main incision|clear corneal incision|keratome', '02'),
]
COMPLICATION = re.compile(r'ruptur|prolaps|bleed|hemorrh', re.I)
L = []
P = L.append


def pct(a, b, nd=1):
    return '-' if not b else f'{100 * a / b:.{nd}f}'


# ------------------------------------------------------------------------------------------- ground truth
def load_ann():
    gt = {}
    for f in glob.glob(str(ANN / 'bundle*' / 'case_*.txt')):
        case = Path(f).stem
        ev = []
        for line in open(f, errors='ignore'):
            parts = re.split(r'\t', line.rstrip('\n'))
            if len(parts) < 2:
                continue
            try:
                t = float(parts[0])
            except ValueError:
                continue
            code = parts[1].strip().split(' ')[0]
            note = (' '.join(parts[1].strip().split(' ')[1:]) + ' ' + ' '.join(parts[2:])).strip()
            if re.fullmatch(r'\d{3}', code):
                ev.append((t, code[:2], code[2], note))
        ev.sort()
        steps, notes, open_ = [], [], {}
        for t, s, kind, note in ev:
            if kind == '0':
                open_[s] = t
            elif kind == '1' and s in open_:
                steps.append((s, open_.pop(s), t))
            elif kind == '2':
                notes.append((t, s, note))
        gt[case] = dict(steps=steps, notes=notes)
    return gt


GT = load_ann()


def gt_step_at(case, t):
    """Annotated phase at second t ('Idle' between steps, None for not-cataract / unknown)."""
    for s, a, b in GT[case]['steps']:
        if a <= t <= b:
            return STEP2PHASE.get(s)            # None for 10 (not cataract) and point flags
    return 'Idle'


def step_seconds(case, step, lo, hi):
    return {t for s, a, b in GT[case]['steps'] if s == step for t in range(int(max(a, lo)), int(min(b, hi)) + 1)}


def case_of(video):
    m = re.search(r'(case_\d+)\.mp4$', str(video or ''))
    return m.group(1) if m else None


def usable(case):
    return case in GT and case not in BAD and GT[case]['steps']


# ------------------------------------------------------------------------------------------- tool calls
def text_of(c):
    if c is None:
        return ''
    if isinstance(c, dict):
        return text_of(c.get('content')) if c.get('type') == 'text' else ''
    if isinstance(c, list):
        return '\n'.join(text_of(x) for x in c)
    return str(c)


def calls_from(ms):
    out, last = [], None
    for m in ms:
        if m.get('role') == 'assistant' and m.get('tool_calls'):
            f = m['tool_calls'][0]['function']
            args = f.get('arguments')
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            last = None if 'error' in m else dict(name=f['name'], args=args or {})
        elif m.get('role') == 'tool' and last is not None:
            t = text_of(m.get('content'))
            if t.strip():
                last['out'] = t
                out.append(last)
            last = None
    return out


def collect():
    calls = []                       # (source, call)
    for name, sub, run in MR.run_dirs():
        if sub not in ('end', 'end200'):
            continue
        recs, _ = MR.load_preds(run)
        bad = sum(1 for r in recs if '[LagentAgentError]' in json.dumps(MR.msgs(r)[:1], default=str)) if recs else 0
        if len(recs) < 190 or bad > 0.2 * len(recs) or not MR.summary_of(run):
            continue
        for r in recs:
            calls += [(name, c) for c in calls_from(MR.msgs(r))]
    for k, it in json.loads((DATA / 'dataset.json').read_text()).items():
        calls += [('gold', c) for c in calls_from(it['dialogs'])]
    return calls


ALL = collect()
SPAN = r'(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)s'


def window_from_header(out):
    m = re.search(r'(?:Phases in|Searched) ' + SPAN, out)
    return (float(m.group(1)), float(m.group(2))) if m else None


def window_from_args(args, dur):
    def f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    s, e = f(args.get('start_time')), f(args.get('end_time'))
    return (s if s is not None else 0.0, e if e is not None else dur) if dur else None


DUR = {}
for src, c in ALL:
    m = re.search(r'Video duration: ([\d.]+)s', c['out'])
    if m and case_of(c['args'].get('video')):
        DUR[case_of(c['args'].get('video'))] = float(m.group(1))

# ================================================================================================ report
BAR = '=' * 112
P(BAR)
P('TOOL RELIABILITY ON CATARACT VIDEO                                      tools/final_cvpr/tool_reliability.py')
P(BAR)
P(__doc__.split('\n', 3)[3].strip())
P(f'\nAnnotated videos: {len(GT)}; excluded for annotation defects: ' + ', '.join(f'{k} ({v})' for k, v in BAD.items()))
P(f'Successful tool calls collected: {len(ALL)} ({sum(1 for s, _ in ALL if s == "gold")} from the gold trajectories, the rest from '
  f'{len({s for s, _ in ALL if s != "gold"})} end-to-end runs).')

# ---------------------------------------------------------------------------- PhaseRecognition
P(f'\n{BAR}\n1. PhaseRecognition (Qwen3-VL-32B labels 48 evenly spaced frames; neighbouring labels merged into segments)\n{BAR}')
P('Mapping: Incision <- side + main incision; Viscous agent injection <- visco injection; Rhexis; Hydrodissection; Phacoemulsification;\n'
  'Irrigation and aspiration <- cortical removal (tool label "Capsule polishing" counted as I&A); Lens implant setting-up <- lens insertion;\n'
  'Viscous agent removal <- OVD removal; Tonifying and antibiotics <- wound hydration / suture; Idle <- seconds between annotated steps.\n'
  'Every second of the call window is scored (seconds annotated "not cataract surgery" are skipped).')
conf = collections.defaultdict(collections.Counter)
per_src = collections.defaultdict(lambda: [0, 0, 0, 0])      # src -> [seconds, right, seconds excl idle, right excl idle]
by_res = collections.defaultdict(lambda: [0, 0])
ncalls = collections.Counter()
for src, c in ALL:
    if c['name'] != 'PhaseRecognition':
        continue
    case = case_of(c['args'].get('video'))
    w = window_from_header(c['out'])
    if not usable(case) or not w:
        continue
    segs = [(PRED_ALIAS.get(m.group(1).strip(), m.group(1).strip()), float(m.group(2)), float(m.group(3)))
            for m in re.finditer(r'^- (.+?): ' + SPAN, c['out'], re.M)]
    if not segs:
        continue
    ncalls[src] += 1
    step = (w[1] - w[0]) / 48
    res = 'full video (>=10 s/sample)' if step >= 10 else '2-10 s/sample' if step >= 2 else '<2 s/sample'
    key = 'gold' if src == 'gold' else 'agents'
    for t in range(int(w[0]) + 1, int(w[1])):
        g = gt_step_at(case, t)
        if g is None:
            continue
        p = next((lab for lab, lo, hi in segs if lo <= t <= hi), 'Unknown')
        ok = p == g
        if key == 'agents':
            conf[g][p] += 1
        for k_ in (key, 'all'):
            per_src[k_][0] += 1
            per_src[k_][1] += ok
            if g != 'Idle':
                per_src[k_][2] += 1
                per_src[k_][3] += ok
        if key == 'agents':
            by_res[res][0] += 1
            by_res[res][1] += ok
P(f'Calls scored: {sum(ncalls.values())} ({ncalls["gold"]} gold, {sum(v for k, v in ncalls.items() if k != "gold")} from agents).')
P(MR.table(['source', 'seconds', 'accuracy', 'seconds (no Idle)', 'accuracy (no Idle)'],
           [[k, v[0], pct(v[1], v[0]), v[2], pct(v[3], v[2])] for k, v in sorted(per_src.items())]))
P('  agents = real tool executions; gold = outputs written from the annotation (sanity check of the scoring, not a tool result).')
P('\n  by sampling density of the call (real tool executions only):')
P(MR.table(['window', 'seconds', 'accuracy'], [[k, v[0], pct(v[1], v[0])] for k, v in sorted(by_res.items())]))
rows = []
f1s = []
for ph in PHASES:
    tp = conf[ph][ph]
    gt_n = sum(conf[ph].values())
    pr_n = sum(conf[g][ph] for g in conf)
    prec = tp / pr_n if pr_n else 0
    rec = tp / gt_n if gt_n else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    f1s.append(f1)
    top = ', '.join(f'{p} {pct(n, gt_n, 0)}%' for p, n in conf[ph].most_common(3) if p != ph)
    rows.append([ph, gt_n, f'{100 * prec:.1f}', f'{100 * rec:.1f}', f'{100 * f1:.1f}', top])
P('\n  per phase (real tool executions only; precision / recall / F1 over seconds):')
P(MR.table(['annotated phase', 'seconds', 'precision', 'recall', 'F1', 'most common confusions'], rows))
P(f'  macro F1 over the {len(PHASES)} labels: {100 * sum(f1s) / len(f1s):.1f}')

# ---------------------------------------------------------------------------- grounding of step queries
P(f'\n{BAR}\n2. TemporalGrounding (32 frames) / EventDetection (48 frames) on queries that name a surgical step\n{BAR}')
P('A query is mapped to a step by keywords (rules in the script; e.g. "capsulorhexis" -> rhexis, "viscoelastic ... removed" -> OVD removal).\n'
  'Within the call window: present = the annotated step overlaps the window. hit = some returned second is inside the step;\n'
  'precision = returned seconds inside the step / returned seconds; recall = step seconds returned / step seconds in the window;\n'
  'false alarm = something returned although the step is not in the window.')
stat = collections.defaultdict(lambda: collections.Counter())
precs = collections.defaultdict(list)
recs_ = collections.defaultdict(list)
per_step = collections.defaultdict(lambda: collections.Counter())
for src, c in ALL:
    if c['name'] not in ('TemporalGrounding', 'EventDetection'):
        continue
    case = case_of(c['args'].get('video'))
    if not usable(case):
        continue
    q = str(c['args'].get('query') or c['args'].get('event') or '').lower()
    st = next((s for pat, s in QUERY_STEP if re.search(pat, q)), None)
    if not st:
        continue
    w = window_from_header(c['out']) or window_from_args(c['args'], DUR.get(case))
    if not w:
        continue
    found = 'not found' not in c['out'] and 'not detected' not in c['out']
    spans = [(float(a), float(b)) for a, b in re.findall(SPAN, c['out'].split('occurs at:')[-1].split('detected at:')[-1])] if found else []
    pred = {t for a, b in spans for t in range(int(a), int(b) + 1) if w[0] <= t <= w[1]}
    g = step_seconds(case, st, w[0], w[1])
    k = (c['name'], 'gold' if src == 'gold' else 'agents')
    stat[k]['calls'] += 1
    if g:
        stat[k]['present'] += 1
        hit = bool(pred & g)
        stat[k]['hit'] += hit
        stat[k]['missed (returned nothing)'] += not pred
        stat[k]['returned only outside'] += bool(pred) and not hit
        if pred:
            precs[k].append(len(pred & g) / len(pred))
        recs_[k].append(len(pred & g) / len(g))
        if src != 'gold':
            per_step[(c['name'], st)]['present'] += 1
            per_step[(c['name'], st)]['hit'] += hit
    else:
        stat[k]['absent'] += 1
        stat[k]['false alarm'] += bool(pred)
rows = []
for k in sorted(stat):
    s = stat[k]
    rows.append([k[0], k[1], s['calls'], s['present'], pct(s['hit'], s['present']), pct(s['missed (returned nothing)'], s['present']),
                 pct(s['returned only outside'], s['present']),
                 f'{100 * sum(precs[k]) / len(precs[k]):.1f}' if precs[k] else '-',
                 f'{100 * sum(recs_[k]) / len(recs_[k]):.1f}' if recs_[k] else '-',
                 s['absent'], pct(s['false alarm'], s['absent'])])
P(MR.table(['tool', 'source', 'calls', 'step present', 'hit %', 'missed %', 'only outside %', 'mean precision', 'mean recall',
            'step absent', 'false alarm %'], rows))
names = {'01': 'side incision', '02': 'main incision', '03': 'rhexis', '04': 'hydrodissection', '05': 'phaco', '06': 'cortical removal',
         '07': 'lens insertion', '08': 'OVD removal', '09': 'wound hydration', '12': 'visco injection'}
P('\n  hit rate per step (real tool executions where the step is in the window):')
P(MR.table(['tool', 'step', 'calls', 'hit %'],
           [[t, names.get(s, s), v['present'], pct(v['hit'], v['present'])] for (t, s), v in sorted(per_step.items())]))

# ---------------------------------------------------------------------------- complications
P(f'\n{BAR}\n3. EventDetection / TemporalGrounding on complication queries (rupture, prolapse, bleeding) vs the annotators\' event notes\n{BAR}')
P('Real tool executions only. hit = a returned span within 15 s of an annotator note naming the same complication in that video; false alarm = something returned in a\n'
  'video with no such note. The notes are sparse (only events the annotator wrote down), so false alarms are an upper bound.')
cs = collections.Counter()
for src, c in ALL:
    if c['name'] not in ('TemporalGrounding', 'EventDetection'):
        continue
    case = case_of(c['args'].get('video'))
    q = str(c['args'].get('query') or c['args'].get('event') or '')
    m = COMPLICATION.search(q)
    if src == 'gold' or not usable(case) or not m:
        continue
    kw = m.group(0).lower()[:5]
    notes = [t for t, s, note in GT[case]['notes'] if kw in note.lower()]
    found = 'not found' not in c['out'] and 'not detected' not in c['out']
    spans = [(float(a), float(b)) for a, b in re.findall(SPAN, c['out'].split('occurs at:')[-1].split('detected at:')[-1])] if found else []
    cs['calls'] += 1
    if notes:
        cs['event annotated'] += 1
        cs['hit'] += any(a - 15 <= t <= b + 15 for t in notes for a, b in spans)
    else:
        cs['no such note'] += 1
        cs['false alarm'] += bool(spans)
P(f'  calls {cs["calls"]}; with the event annotated in the video {cs["event annotated"]}: hit {pct(cs["hit"], cs["event annotated"])}%; '
  f'without such a note {cs["no such note"]}: something returned {pct(cs["false alarm"], cs["no such note"])}%.')

# ---------------------------------------------------------------------------- not measurable
P(f'\n{BAR}\n4. TOOLS WITHOUT GROUND TRUTH HERE\n{BAR}')
P('InstrumentDetection (Grounding DINO), AnatomySegmentation / Measure (SAM), VideoDescription / ImageDescription /\n'
  'RegionAttributeDescription (Qwen3-VL-32B free text), MotionAnalysis, ToolTracking: no instrument boxes, masks or reference descriptions\n'
  'exist for the frames these tools saw, so their accuracy cannot be measured from existing data. Options: (i) Cataract-1K\'s instrument /\n'
  'anatomy segmentation subset (a separate frame set, not used here) for InstrumentDetection and AnatomySegmentation; (ii) a clinician check\n'
  'of ~50 outputs per perception tool. Calculator and KeyFrame are deterministic (exact).')

OUT.write_text('\n'.join(L) + '\n')
print('\n'.join(L))
