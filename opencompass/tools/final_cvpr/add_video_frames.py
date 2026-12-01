"""Give the phase_comment / phase_timeline questions sampled frames, like the rhexis questions have (run from opencompass/).

Each full video gets at most MAX_FRAMES frames, one every >= MIN_STEP s, spread evenly over the video (frame k at the middle of
the k-th equal part). Files are named t_<second, 4 digits>.jpg (the agent sees the names, so they tell it the time) and go to
data/Final_CVPR_clean/all/video_frames/<case>/. The video itself stays in "files" first, the frame folder is added after it
(the same order as rhexis: video, then image folder).

It never touches dataset.json (running evaluations read it): the new samples go to dataset.with_frames.json. After the
running jobs are done:  python tools/final_cvpr/add_video_frames.py --swap   (keeps dataset.json as dataset.no_frames.json).

  python tools/final_cvpr/add_video_frames.py --limit 3        # try 3 videos
  python tools/final_cvpr/add_video_frames.py --workers 8      # extract (resumable) and write dataset.with_frames.json
  python tools/final_cvpr/add_video_frames.py --swap
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ALL = Path('data/Final_CVPR_clean/all')
MAX_FRAMES, MIN_STEP = 32, 10.0


def duration(video):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(video)],
                         capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def frame_times(dur):
    n = max(1, min(MAX_FRAMES, math.ceil(dur / MIN_STEP)))
    return [(k + 0.5) * dur / n for k in range(n)]


def extract(video, out_dir):
    """All frames of one video (resumable: existing files are kept). Returns (frames, seconds)."""
    t0 = time.time()
    dur = duration(video)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    for t in frame_times(dur):
        dst = out_dir / f't_{int(round(t)):04d}.jpg'
        if dst.exists() and dst.stat().st_size > 0:
            continue
        tmp = dst.with_name(dst.name + '.part.jpg')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t:.2f}', '-i', str(video), '-frames:v', '1', '-q:v', '3',
                        str(tmp)], check=True)
        os.replace(tmp, dst)
        made += 1
    return len(list(out_dir.glob('t_*.jpg'))), made, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='only the first N videos (no dataset written)')
    ap.add_argument('--swap', action='store_true')
    args = ap.parse_args()

    if args.swap:
        new, cur, old = ALL / 'dataset.with_frames.json', ALL / 'dataset.json', ALL / 'dataset.no_frames.json'
        assert new.exists(), 'run the extraction first'
        assert not old.exists(), f'{old} exists: already swapped?'
        os.replace(cur, old)
        os.replace(new, cur)
        print('dataset.json now has frames; the old file is dataset.no_frames.json')
        return

    data = json.loads((ALL / 'dataset.json').read_text())
    cases = {}
    for k, item in data.items():
        if item['set'] == 'rhexis':
            continue
        vid = next(f['path'] for f in item['files'] if f['type'] == 'video')
        cases.setdefault(re.search(r'case_\d+', vid).group(), vid)
    todo = sorted(cases.items())[:args.limit or None]
    print(f'{len(todo)} videos to sample (max {MAX_FRAMES} frames, step >= {MIN_STEP:.0f} s)', file=sys.stderr)
    t0, total, done = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(extract, ALL / vid, ALL / 'video_frames' / case): case for case, vid in todo}
        for fut in as_completed(futs):
            n, made, sec = fut.result()
            total += n
            done += 1
            if done % 20 == 0 or done == len(todo) or args.limit:
                print(f'  {done}/{len(todo)} videos, {total} frames, {(time.time() - t0) / 60:.1f} min '
                      f'(last: {futs[fut]} {n} frames in {sec:.0f}s)', file=sys.stderr)
    if args.limit:
        return
    changed = 0
    for k, item in data.items():
        if item['set'] == 'rhexis':
            continue
        vid = next(f['path'] for f in item['files'] if f['type'] == 'video')
        case = re.search(r'case_\d+', vid).group()
        folder = f'video_frames/{case}/'
        assert any((ALL / folder).glob('t_*.jpg')), f'no frames for {case}'
        if not any(f['type'] == 'image' for f in item['files']):
            item['files'].append({'type': 'image', 'path': folder, 'url': None})
            changed += 1
    (ALL / 'dataset.with_frames.json').write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(f'dataset.with_frames.json written: {changed} samples got a frame folder; dataset.json untouched')


if __name__ == '__main__':
    main()
