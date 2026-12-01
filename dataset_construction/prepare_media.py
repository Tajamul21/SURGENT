"""Rebuild every video, clip and image the SURGENT JSON files reference, from the public source videos.

The release ships JSON only. This script recreates the media folder next to dataset.json:

  clips/<case>.mp4            capsulorhexis clips, cut from Cataract-1K with the times in clip_boundaries.json
  frames_1fps/<case>/         1 frame per second of each clip (frame_000.jpg = clip start), plus frame_end.jpg
  videos/<name>.mp4           the full source videos (copied or linked)
  traj_frames/<case>/t_SSSS.jpg   frames at second SSSS of a full video (key frames in the reference trajectories)
  frames_48/<name>/frame_KK_tTTTTT.T.jpg   48 frames per video at the time in the file name (generated questions)

Usage:
  python prepare_media.py --data SURGENT_data --videos /path/to/source_videos --out <opencompass>/data/Final_CVPR_clean/all

--videos is searched recursively by file name, so keep the three datasets in any layout under it:
  Cataract-1K (case_2xxx / case_4xxx / case_5xxx), Cataract-101 (case_XXX), Cataract-LMM (RV_*, SK_*, PH_*).
Needs ffmpeg and OpenCV. --link hard-links the full videos instead of copying them.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import cv2

IMG = re.compile(r'((?:frames_1fps|traj_frames|frames_48)/[A-Za-z0-9_./-]+?\.jpg)')


def find_videos(root):
    index = {}
    for dirpath, _, names in os.walk(root):
        for n in names:
            if n.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                index.setdefault(n, os.path.join(dirpath, n))
    return index


def frame_at(video, t, dst):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f'no frame at {t:.1f}s in {video}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), f)


def last_frame(video, dst):
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for idx in range(n - 1, max(n - 30, 0), -1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if ok:
            cv2.imwrite(str(dst), f)
            break
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='folder with dataset.json, clip_boundaries.json, videos.json')
    ap.add_argument('--videos', required=True, help='root folder of the source videos (searched recursively)')
    ap.add_argument('--out', required=True, help='media folder to create (put dataset.json in the same folder)')
    ap.add_argument('--link', action='store_true', help='hard-link full videos instead of copying')
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    src = find_videos(args.videos)
    videos = json.loads((data / 'videos.json').read_text())
    bounds = json.loads((data / 'clip_boundaries.json').read_text())

    # 1. full videos
    missing = []
    for v in videos:
        if not v['file'].startswith('videos/'):
            continue
        name = os.path.basename(v['file'])
        dst = out / v['file']
        if dst.exists():
            continue
        if name not in src:
            missing.append(name)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        (os.link if args.link else shutil.copy)(src[name], dst)
    # 2. clips (re-encoded so each clip starts on the annotated frame) and their 1 fps frames
    for b in bounds:
        clip = out / b['clip']
        case = Path(b['clip']).stem
        if not clip.exists():
            if b['source_video'] not in src:
                missing.append(b['source_video'])
                continue
            clip.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f"{b['start_s']:.3f}", '-i', src[b['source_video']],
                            '-t', f"{b['end_s'] - b['start_s']:.3f}", '-an', '-c:v', 'libx264', '-crf', '16', str(clip)], check=True)
        fdir = out / 'frames_1fps' / case
        if not fdir.exists():
            fdir.mkdir(parents=True)
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(clip), '-vf', 'fps=1:round=down', '-start_number', '0',
                            '-q:v', '2', str(fdir / 'frame_%03d.jpg')], check=True)
            last_frame(str(clip), fdir / 'frame_end.jpg')
    # 3. single frames referenced by the questions and reference trajectories
    refs = set(IMG.findall((data / 'dataset.json').read_text()))
    by_video = {os.path.basename(v['file']).rsplit('.', 1)[0]: str(out / v['file']) for v in videos}
    for r in sorted(refs):
        dst = out / r
        if dst.exists() or r.startswith('frames_1fps/'):
            continue
        folder, name = r.split('/')[1], os.path.basename(r)
        m = re.match(r't_(\d+)\.jpg$', name) or re.match(r'frame_\d+_t([\d.]+)\.jpg$', name)
        if not m or folder not in by_video or not os.path.exists(by_video[folder]):
            missing.append(r)
            continue
        frame_at(by_video[folder], float(m.group(1)), dst)
    # frames_48 folders are listed whole in "files": fill each with its 48 frames (names carry the times)
    for v in videos:
        name = os.path.basename(v['file']).rsplit('.', 1)[0]
        if v['questions'].get('gpt_generated') and os.path.exists(by_video.get(name, '')):
            n = 48
            for k in range(n):
                t = (k + 0.5) * v['duration_s'] / n
                dst = out / 'frames_48' / name / f'frame_{k:02d}_t{t:07.1f}.jpg'
                if not dst.exists() and not any((out / 'frames_48' / name).glob(f'frame_{k:02d}_t*.jpg')):
                    frame_at(by_video[name], t, dst)
    print(f'done: {out}')
    if missing:
        print(f'{len(set(missing))} source files not found under --videos, e.g. {sorted(set(missing))[:5]}')


if __name__ == '__main__':
    main()
