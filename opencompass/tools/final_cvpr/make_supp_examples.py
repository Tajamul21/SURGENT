"""Qualitative examples for the supplementary.

  python tools/final_cvpr/make_supp_examples.py --out ../supp_examples

For each example question (one per question set, from the 200-question subset): 8 of the 32 frames the agents saw
(same sampling: the middle of each of n equal parts), the key frames of the reference trajectory, the question, the
reference trajectory and answer, and the end-to-end trajectories of three agents with their answer score and the
judge's scores. Writes examples/<id>/{example.md, frames/, figure.png} and figures/<id>.png.
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path

import cv2

sys.path.insert(0, 'tools/final_cvpr')
import judge_reasoning as JR  # noqa: E402

ROOT = Path('outputs/final_run')
DATA = 'data/Final_CVPR_clean/all'
AGENTS = [  # folder, display name, run, prediction file name, judge scores
    ('claude-opus-5.5', 'Claude-Opus-5.5', 'claude-opus-5.5/end/claude-opus-5.5-final_all_20261112_000837', 'final_subset200_end',
     'claude-opus-5.5/reasoning_direct_subset200/claude-opus-5.5-final/scores.csv'),
    ('gpt-6-astra', 'GPT-6 Astra', 'gpt-6-astra/end200/gpt-6-astra-final_subset200_merged', 'final_subset200_end',
     'gpt-6-astra/reasoning_direct_subset200/gpt-6-astra-final/scores.csv'),
    ('qwen3.8-27b', 'Qwen3.8-27B', 'qwen3.8-27b/end/qwen3.8-27b-final_all_20261110_232738', 'final_all_end',
     'qwen3.8-27b/reasoning_direct/qwen3.8-27b-final/scores.csv'),
]
EXAMPLES = [  # (id, question key, what the example shows)
    ('ex1_rhexis_false_premise', '192', 'Capsulorhexis clip, a question with a false premise (no forceps in the clip)'),
    ('ex2_comment_closure', '1177', 'Surgeon-comment question on a full video'),
    ('ex3_timeline_interval', '2421', 'Timeline question on a full video (interval between two steps)'),
    ('ex4_technique_tear_direction', '3161', 'Surgical-technique question on a full video (direction of the capsulorhexis tear)'),
]
SET_NAME = {'rhexis': 'Capsulorhexis clip', 'phase_comment': 'Surgeon comment (full video)',
            'phase_timeline': 'Timeline (full video)', 'gpt_generated': 'Generated question (full video)'}


def clean(s, root):
    s = s.replace(root.rstrip('/') + '/', '')
    s = re.sub(r'/home/[^\s"\\]*?/Final_CVPR_clean/all/', '', s)
    return re.sub(r'/home/[^\s"\\,)\]]*/([^/\s"\\,)\]]+)', r'\1', s)


def frames(video, n=8):
    cap = cv2.VideoCapture(video)
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25.0
    out = []
    for i in range(n):
        idx = min(total - 1, int((i + 0.5) * total / n))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if ok:
            out.append((idx / fps, f))
    cap.release()
    return out, total / fps


def calls_of(steps):
    out = []
    for s in steps:
        if s.get('tool_calls'):
            fn = s['tool_calls'][0]['function']
            out.append((fn['name'], bool(s.get('error'))))
    return out


def figure(path, ex_title, q, ref, frs, agents):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(frs)
    fig = plt.figure(figsize=(16, 8.6), dpi=150)
    gs = fig.add_gridspec(3, n, height_ratios=[0.5, 0.36, 1.45], hspace=0.08, wspace=0.03)
    for i, (t, f) in enumerate(frs):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        ax.set_title(f'{t:.0f} s', fontsize=9)
        ax.axis('off')
    ax = fig.add_subplot(gs[1, :])
    ax.axis('off')
    ax.text(0, 0.98, ex_title, fontsize=12, fontweight='bold', va='top')
    ax.text(0, 0.70, 'Q: ' + textwrap.fill(q, 160), fontsize=10.5, va='top')
    ax.text(0, 0.22, textwrap.fill('Reference: ' + textwrap.shorten(ref, 330), 170), fontsize=10, va='top', color='#1a5e20')
    boxes = gs[2, :].subgridspec(1, 3, wspace=0.04)
    for j, a in enumerate(agents):
        ax = fig.add_subplot(boxes[0, j])
        ax.axis('off')
        ok = a['score'] >= 0.5
        col = '#1a7f37' if ok else '#b42318'
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=col, lw=1.5))
        ax.text(0.03, 0.97, f"{a['name']}   {'correct' if ok else 'wrong'} (Ans {a['score']:.1f})",
                fontsize=11, fontweight='bold', color=col, va='top', transform=ax.transAxes)
        calls = a['calls']
        ctext = ' > '.join((('invalid call' if nm in ('NoAction', 'InvalidAction') else nm + ' (failed)') if bad else nm) for nm, bad in calls[:8]) + (' > ...' if len(calls) > 8 else '')
        ax.text(0.03, 0.88, textwrap.fill(f'Tool calls ({len(calls)}): ' + (ctext or 'none'), 54),
                fontsize=8.5, va='top', transform=ax.transAxes, family='monospace')
        ax.text(0.03, 0.62, 'Final answer:\n' + textwrap.fill(textwrap.shorten(a['answer'].replace('**', '') or '(no final answer; stopped at the turn limit)', 400), 56),
                fontsize=9, va='top', transform=ax.transAxes)
        j_ = a['judge']
        jt = '   '.join(f"{m} {float(j_[m]):.2f}" if j_.get(m) not in (None, '') else f'{m} n/a' for m in ('EG', 'SWC', 'IAF', 'CFR'))
        ax.text(0.03, 0.04, 'Judge: ' + jt, fontsize=9, va='bottom', transform=ax.transAxes, color='#444')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    root = str(Path(DATA).absolute())
    full = JR.load_dataset(DATA, 'dataset.json')
    sub = JR.load_dataset(DATA, 'dataset_subset200.json')
    by_key = {s['key']: s for s in full}
    sets = {k: v['set'] for k, v in json.loads(Path(DATA, 'dataset.json').read_text()).items()}
    traj = {}
    for folder, name, run, dname, jcsv in AGENTS:
        preds = JR.load_predictions(next(iter(JR.find_prediction_files(str(ROOT / run), dname).values())))
        keys = [s['key'] for s in (full if dname == 'final_all_end' else sub)]
        assert len(keys) == len(preds)
        scores = {r['key']: r for r in csv.DictReader(open(ROOT / jcsv))}
        traj[folder] = {k: (p[1], scores.get(k, {})) for k, p in zip(keys, preds)}
    ans = {}
    for l in open(ROOT / '_analysis/per_question_v3.jsonl'):
        r = json.loads(l)
        if r['mode'] == 'end':
            ans[(r['model'], r['key'])] = float(r['score'])
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    index = []
    for ex_id, key, what in EXAMPLES:
        s = by_key[key]
        d = out / 'examples' / ex_id
        (d / 'frames').mkdir(parents=True, exist_ok=True)
        video = os.path.join(DATA, s['video'])
        frs, dur = frames(video)
        for t, f in frs:
            cv2.imwrite(str(d / 'frames' / f'frame_{t:06.1f}s.jpg'), f)
        ref_imgs = []
        ref_text = JR.render_trajectory(JR.gold_steps(s['gold']), root)
        for m in dict.fromkeys(re.findall(r'((?:traj_frames|frames_1fps|frames_48)/[^\s\]\'"]+\.jpg)', clean(ref_text, root))):
            src = os.path.join(DATA, m)
            if os.path.isfile(src):
                dst = d / 'frames' / ('reference_' + m.replace('/', '_'))
                shutil.copy(src, dst)
                ref_imgs.append(dst.name)
        ref_answer = JR.render_references(s)
        agents = []
        md = [f'# {ex_id}: {what}\n', f'Question key: {key} | Set: {SET_NAME[sets[key]]} | Video: `{s["video"]}` ({dur:.0f} s)\n',
              '## Question\n', s['question'].strip() + '\n',
              '## Frames\n', 'Eight of the 32 frames every agent received (the middle of each of 8 equal parts):\n',
              ' '.join(f'![{t:.0f} s](frames/frame_{t:06.1f}s.jpg)' for t, _ in frs) + '\n']
        if ref_imgs:
            md += ['Frames used by the tools in the reference trajectory:\n', ' '.join(f'![](frames/{n})' for n in ref_imgs) + '\n']
        md += ['## Reference (clinician-verified)\n', '```', clean(JR.render_trajectory(JR.gold_steps(s['gold']), root), root), '```\n',
               'Reference answers:\n', '```', clean(ref_answer, root), '```\n']
        for folder, name, *_ in AGENTS:
            steps, j = traj[folder][key]
            sc = ans.get((folder, key), 0.0)
            fa = JR.final_answer(steps) or ''
            agents.append(dict(name=name, score=sc, calls=calls_of(steps), answer=clean(fa, root), judge=j))
            jt = ', '.join(f'{m} {float(j[m]):.2f}' if j.get(m) not in (None, '') else f'{m} n/a' for m in ('EG', 'SWC', 'IAF', 'CFR', 'ABS', 'SCR'))
            md += [f'## {name}: {"correct" if sc >= 0.5 else "wrong"} (answer score {sc:.1f})\n', f'Judge (Gemini 2.5 Flash Lite): {jt}\n',
                   '```', clean(JR.render_trajectory(steps, root), root), '```\n']
        (d / 'example.md').write_text('\n'.join(md))
        title = f'{ex_id.split("_")[0].upper().replace("EX", "Example ")}: {SET_NAME[sets[key]]}'
        figure(d / 'figure.png', title, s['question'].strip(), clean(ref_answer.split('\n')[0].lstrip('1. '), root), frs, agents)
        shutil.copy(d / 'figure.png', out / 'figures' / f'{ex_id}.png')
        index.append((ex_id, key, what, [(a['name'], a['score'], len(a['calls'])) for a in agents]))
        print(ex_id, [(a['name'], a['score'], len(a['calls'])) for a in agents], flush=True)
    json.dump(index, open(out / 'examples' / 'index.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
