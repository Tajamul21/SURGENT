"""Per-question scores for every official final run (read-only on the runs; run from opencompass/).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 python tools/final_cvpr/per_question_scores.py

The runs only store totals. This re-scores each answer with the evaluator's own answer_score()
(regex / NLI / phase rules, exactly as GTABenchEvaluator.score does) and writes one row per
(model, mode, question) to outputs/final_run/_analysis/per_question.jsonl, plus a check table
comparing the re-computed totals with the summary csv of each run.

End-to-end rows also keep the trajectory in a compact form (each tool call: name, arguments, whether it failed,
error type, the tool output text cut to 600 chars) so later analyses need not reload the predictions.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, 'tools/final_cvpr')
sys.path.insert(0, '.')
import make_report as MR  # noqa: E402  (run_dirs, load_preds, summary_of, msgs)
from opencompass.datasets.gta_bench import GTABenchEvaluator  # noqa: E402

OUT = Path('outputs/final_run/_analysis')
DATA = Path('data/Final_CVPR_clean/all')


def official_runs():
    off = {}
    for name, sub, run in MR.run_dirs():
        mode = 'step' if sub == 'step' else 'end' if sub in ('end', 'end200') else None
        if not mode:
            continue
        s = MR.summary_of(run)
        recs, _ = MR.load_preds(run)
        bad = sum(1 for r in recs if '[LagentAgentError]' in json.dumps(MR.msgs(r)[:1], default=str)) if recs else 0
        if s and len(recs) >= 190 and bad <= 0.2 * len(recs):
            if (name, mode) not in off or len(recs) >= off[(name, mode)][1]:
                off[(name, mode)] = (run, len(recs), s)
    return off


def dataset_for(recs):
    full = json.loads((DATA / 'dataset.json').read_text())
    sub = json.loads((DATA / 'dataset_subset200.json').read_text())
    for d in ([sub] if len(recs) <= 200 else []) + [full]:
        items = list(d.items())
        if len(items) < len(recs):
            continue
        ok = sum(MR.rec_question(r) == MR.first_user(it) for r, (_, it) in zip(recs, items))
        if ok >= 0.97 * len(recs):
            return items[:len(recs)], ok
    raise SystemExit('could not align records with the dataset')


def text_of(c):
    if c is None:
        return None
    if isinstance(c, dict):
        return text_of(c.get('content')) if c.get('type') == 'text' else json.dumps(c, default=str)
    if isinstance(c, list):
        return '\n'.join(filter(None, (text_of(x) for x in c)))
    return str(c)


def compact_traj(ms):
    calls, last = [], None
    for m in ms:
        if m['role'] == 'assistant' and m.get('tool_calls'):
            f = m['tool_calls'][0]['function']
            last = dict(name=f['name'], args=f.get('arguments'), failed='error' in m,
                        err=(m.get('error') or {}).get('type'), err_msg=((m.get('error') or {}).get('msg') or '')[:300], out=None)
            calls.append(last)
        elif m['role'] == 'tool' and last is not None:
            t = text_of(m.get('content'))
            last['out'] = t[:600] if t else t
            last = None
    return calls


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = GTABenchEvaluator(mode='every', subjective='nli')
    rows, checks = [], []
    only = [m for m in os.environ.get('ONLY_MODELS', '').split(',') if m]
    for (model, mode), (run, n, summ) in sorted(official_runs().items()):
        if only and model not in only:
            continue
        recs, _ = MR.load_preds(run)
        items, ok = dataset_for(recs)
        tot = 0.0
        for rec, (key, it) in zip(recs, items):
            ref = it['gt_answer']
            q = MR.first_user(it)
            kind = ev.answer_kind(ref)
            score, answer = 0.0, None
            row = dict(model=model, mode=mode, key=key, set=it.get('set'), kind=kind, aligned=MR.rec_question(rec) == q)
            if mode == 'end':
                ms = MR.msgs(rec)
                t, a = ev.get_response_type(ms[-1]) if ms else (None, None)
                if t == 'answer' and a:
                    answer = a
                    score, _ = ev.answer_score(a, ref, q)
                row['calls'] = compact_traj(ms)
            else:
                preds, gts = rec['prediction'], rec['gold']
                steps = []
                for p, g in zip(preds, gts):
                    pt, p_ = ev.get_response_type(p)
                    gt, g_ = ev.get_response_type(g)
                    steps.append(dict(gold=g_['name'] if gt == 'tool' else gt, pred=p_['name'] if pt == 'tool' else pt,
                                      failed='error' in p))
                    if pt == gt == 'answer':
                        answer = p_
                        score, _ = ev.answer_score(p_, ref, q)
                row['steps'] = steps
            row['score'] = float(score)
            row['answer'] = (answer or '')[:1500]
            tot += score
            rows.append(row)
        acc = 100 * tot / len(recs)
        ref_acc = summ.get('answer_acc')
        checks.append((model, mode, len(recs), ok, round(acc, 2), ref_acc))
        print(model, mode, len(recs), 'aligned', ok, 'acc', round(acc, 2), 'summary', ref_acc, flush=True)
    tag = os.environ.get('OUT_TAG', '')
    with open(OUT / f'per_question{tag}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + '\n')
    with open(OUT / f'per_question_check{tag}.tsv', 'w') as f:
        f.write('model\tmode\tn\taligned\trecomputed_acc\tsummary_acc\n')
        for c in checks:
            f.write('\t'.join(map(str, c)) + '\n')


if __name__ == '__main__':
    main()
