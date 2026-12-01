"""tqdm progress bar for a run: questions done (finished shards + shards still running), and the API spend if there is one.

Read-only: it only looks at the run folder, so it can be started and stopped at any time without affecting the run.

  python tools/final_cvpr/progress.py <run folder> [--total 200] [--spend outputs/final_run/gpt-6-astra/spend.jsonl] [--budget 50]
<run folder> is the folder with predictions/ in it (the run's timestamped folder, or its parent: the newest one is used).
--total defaults to 200 for gpt-6-astra runs and 1905 otherwise.
"""
import argparse
import glob
import json
import os
import sys
import time

from tqdm import tqdm


def newest_run(path):
    if glob.glob(os.path.join(path, 'predictions')):
        return path
    runs = sorted(glob.glob(os.path.join(path, '*/predictions')), key=os.path.getmtime)
    if not runs:
        sys.exit(f'no run with predictions/ under {path}')
    return os.path.dirname(runs[-1])


def done_rows(run):
    n = 0
    for f in glob.glob(os.path.join(run, 'predictions', '*', '*.json')):
        try:
            n += len(json.load(open(f)))
        except (ValueError, OSError):   # a shard being written right now: count it next time
            pass
    return n


def spend(log, pin=10, pout=50):
    calls = usd = 0
    if log and os.path.exists(log):
        for line in open(log):
            try:
                u = json.loads(line)
            except ValueError:
                continue
            calls += 1
            usd += u['in'] * pin / 1e6 + u['out'] * pout / 1e6
    return calls, usd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--total', type=int)
    ap.add_argument('--spend', help='spend.jsonl of an API run (shows calls and dollars)')
    ap.add_argument('--budget', type=float, default=50)
    ap.add_argument('--price-in', type=float, help='USD per MTok in (default: by model in the path: claude 4, gemini 2, else 10)')
    ap.add_argument('--price-out', type=float, help='USD per MTok out (default: claude 20, gemini 12, else 50)')
    ap.add_argument('--every', type=float, default=10, help='seconds between updates')
    args = ap.parse_args()
    run = newest_run(args.run)
    total = args.total or (200 if any(k in run for k in ('astra', 'claude', 'gemini')) else 1905)
    pin, pout = (4, 20) if 'claude' in run else (2, 12) if 'gemini' in run else (10, 50)
    pin, pout = args.price_in or pin, args.price_out or pout
    bar = tqdm(total=total, unit='q', dynamic_ncols=True, desc=os.path.basename(run.rstrip('/'))[-40:])
    try:
        while True:
            n = min(done_rows(run), total)
            bar.n = n
            if args.spend:
                calls, usd = spend(args.spend, pin, pout)
                bar.set_postfix_str(f'{calls} calls, ${usd:.2f} of ${args.budget:.0f}')
            bar.refresh()
            if n >= total:
                break
            time.sleep(args.every)
    except KeyboardInterrupt:
        pass
    bar.close()


if __name__ == '__main__':
    main()
