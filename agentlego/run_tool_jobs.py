"""Run tool jobs directly (no tool server): one JSON line per job in, one per job out (resumable).

  TOOL_VLM=qwen TOOL_VLM_BASE=http://localhost:12581/v1 python run_tool_jobs.py jobs.jsonl outputs.jsonl [--workers 8]

Video paths relative to the dataset folder are resolved against --data.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surgical_tools as ST  # noqa: E402

DATA = os.path.expanduser('<data_root>/catagent_cvpr/opencompass/data/Final_CVPR_clean/all')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs')
    ap.add_argument('out')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--data', default=DATA)
    args = ap.parse_args()
    tools = {n: getattr(ST, n)() for n in ('PhaseRecognition', 'TemporalGrounding', 'EventDetection')}
    jobs = [json.loads(l) for l in open(args.jobs)]
    done = {json.loads(l)['id'] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [j for j in jobs if j['id'] not in done]
    print(f'{len(jobs)} jobs, {len(done)} done, {len(todo)} to run', flush=True)

    def run(j):
        a = dict(j['args'])
        v = a['video']
        if not os.path.isabs(v):
            a['video'] = os.path.join(args.data, v)
        elif not os.path.exists(v):
            a['video'] = os.path.join(args.data, 'videos', os.path.basename(v))
        try:
            return dict(j, output=str(tools[j['tool']].apply(**a)), error=None)
        except Exception as e:
            return dict(j, output='', error=f'{type(e).__name__}: {e}')

    with open(args.out, 'a') as f, ThreadPoolExecutor(args.workers) as ex:
        for n, fut in enumerate(as_completed([ex.submit(run, j) for j in todo]), 1):
            f.write(json.dumps(fut.result()) + '\n')
            f.flush()
            if n % 50 == 0:
                print(n, '/', len(todo), flush=True)


if __name__ == '__main__':
    main()
