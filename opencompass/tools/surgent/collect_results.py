"""Collect the scores of every finished final run into one table (run from opencompass/; read-only on the runs).

For each outputs/surgent_runs/<model>/{step,end}[200] it takes the newest run folder that has a summary csv and reads it.
  step: Inst, Tool, Arg, Summ (= answer_acc of the step run), tool calls and failed calls per question
  end:  Ans, F1 per category (T temporal, P perception, S spatial, M measurement, K knowledge), tool calls / failed calls per question
Per-question = total / number of questions in the run (n_objective + n_subjective + n_timeline + n_comment).
A run with fewer than 1,905 questions is marked n<1905 (the 200-question subset of the API models).

  python tools/surgent/collect_results.py [--out outputs/surgent_runs/results_all.csv] [--latex outputs/surgent_runs/results_all_rows.tex]
"""
import argparse
import csv
import glob
import json
import os


def read(d):
    rs = sorted(glob.glob(os.path.join(d, '*', 'summary', '*.csv')), key=os.path.getmtime)
    if not rs:
        return None
    run = os.path.dirname(os.path.dirname(rs[-1]))
    pf = sorted(glob.glob(os.path.join(run, 'predictions', '*', '*.json')))
    if pf:   # a run whose records are mostly agent crashes ([LagentAgentError]) is not a real run
        recs = list(json.load(open(pf[0])).values())
        if recs and sum('[LagentAgentError]' in json.dumps(r.get('prediction'), default=str)[:400] for r in recs) > 0.5 * len(recs):
            return None
    m = {r[2]: r[4] for r in list(csv.reader(open(rs[-1])))[1:] if len(r) > 4}
    n = sum(float(m.get(k, 0)) for k in ('n_objective', 'n_subjective', 'n_timeline', 'n_comment'))
    return m, int(n)


def f(m, k, nd=2):
    return None if k not in m else round(float(m[k]), nd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='outputs/surgent_runs')
    ap.add_argument('--out', default='outputs/surgent_runs/results_all.csv')
    ap.add_argument('--latex', default='outputs/surgent_runs/results_all_rows.tex')
    args = ap.parse_args()

    cols = ['model', 'step_n', 'Inst', 'Tool', 'Arg', 'Summ', 'step_calls_q', 'step_fail_q',
            'end_n', 'Ans', 'T', 'P', 'S', 'M', 'K', 'end_calls_q', 'end_fail_q']
    rows = []
    for md in sorted(glob.glob(os.path.join(args.root, '*'))):
        name = os.path.basename(md)
        if name.startswith('_') or not os.path.isdir(md):
            continue
        r = dict.fromkeys(cols)
        r['model'] = name
        for mode in ('step', 'end'):
            got = None
            for sub in (mode, mode + '200'):   # the API models' merged 200 run is under end200
                g = read(os.path.join(md, sub))
                if g and g[1] >= 190 and (got is None or g[1] > got[1] or sub.endswith('200')):
                    got = g if got is None or g[1] >= got[1] else got
            if not got:
                continue
            m, n = got
            if mode == 'step':
                r.update(step_n=n, Inst=f(m, 'inst_align'), Tool=f(m, 'tool_acc'), Arg=f(m, 'arg_acc'), Summ=f(m, 'answer_acc'))
                if 'tool_call' in m and n:
                    r['step_calls_q'] = round(float(m['tool_call']) / n, 2)
                    r['step_fail_q'] = round(float(m.get('tool_call_error', 0)) / n, 2)
            else:
                r.update(end_n=n, Ans=f(m, 'answer_acc'), T=f(m, 'temporal_f1'), P=f(m, 'perception_f1'),
                         S=f(m, 'spatial_f1'), M=f(m, 'measurement_f1'), K=f(m, 'knowledge_f1'))
                if 'tool_call' in m and n:
                    r['end_calls_q'] = round(float(m['tool_call']) / n, 2)
                    r['end_fail_q'] = round(float(m.get('tool_call_error', 0)) / n, 2)
        if r['step_n'] or r['end_n']:
            rows.append(r)

    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    def cell(v):
        return '--' if v is None else f'{v:.2f}'
    with open(args.latex, 'w') as fh:
        fh.write('% model & Inst & Tool & Arg & Summ & T & P & S & M & K & Ans & calls/q & fail/q (end-to-end)  -- "--" = not run\n')
        for r in rows:
            star = '$^*$' if (r['step_n'] and r['step_n'] < 1905) or (r['end_n'] and r['end_n'] < 1905) else ''
            vals = [r[k] for k in ('Inst', 'Tool', 'Arg', 'Summ', 'T', 'P', 'S', 'M', 'K', 'Ans', 'end_calls_q', 'end_fail_q')]
            fh.write(f"{r['model']}{star} & " + ' & '.join(cell(v) for v in vals) + ' \\\\\n')
    print(f'{len(rows)} models; wrote {args.out} and {args.latex}')
    print(f"{'model':24}{'stepN':>6}{'Inst':>7}{'Tool':>7}{'Arg':>6}{'Summ':>7} |{'endN':>6}{'Ans':>7}{'T':>7}{'P':>7}{'S':>7}{'M':>7}{'K':>6}{'c/q':>6}{'f/q':>6}")
    for r in rows:
        g = lambda k, w, nd=2: (f'{r[k]:>{w}.{nd}f}' if r[k] is not None else f"{'-':>{w}}")
        print(f"{r['model']:24}{(r['step_n'] or '-'):>6}{g('Inst',7)}{g('Tool',7)}{g('Arg',6)}{g('Summ',7)} |{(r['end_n'] or '-'):>6}{g('Ans',7)}{g('T',7)}{g('P',7)}{g('S',7)}{g('M',7)}{g('K',6)}{g('end_calls_q',6)}{g('end_fail_q',6)}")


if __name__ == '__main__':
    main()
