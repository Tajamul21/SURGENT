"""Set up SURGENT from the data deposit and the public source videos.

The deposit (Johns Hopkins Research Data Repository, DOI 10.7281/T1WHVNFK) contains the annotations only. The videos stay at
their sources. This script

  1. copies the benchmark JSON files into the data folder the evaluation harness reads,
  2. finds the source videos under --sources (matched by file name, any folder layout) and checks each one against the
     SHA-256 in video_manifest.csv, so you know you have exactly the files the benchmark was built on,
  3. calls prepare_media.py, which builds the media folder: the full videos, the 28 capsulorhexis clips (cut from Cataract-1K
     with the times in clip_boundaries.json) and every frame image the questions and reference trajectories use.

Usage:
  python setup_data.py --deposit /path/to/SURGENT_data --sources /path/to/source_videos --out opencompass/data/surgent

Options:
  --verify {sha256,size,none}   how to check the source videos (default sha256; size is fast, none skips the check)
  --link                        hard-link the full videos instead of copying them (same file system only)
  --allow-missing               continue when some videos are not found (tasks on them cannot be run)

Get the videos from (see the licences in the deposit README):
  Cataract-1K   https://doi.org/10.1038/s41597-024-03193-4
  Cataract-101  https://ftp.itec.aau.at/datasets/ovid/cat-101/index.html
  Cataract-LMM  https://mjahmadee.github.io/Cataract-LMM/
Needs Python 3.9+, ffmpeg and OpenCV (pip install opencv-python).
"""
import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare_media  # noqa: E402

LINKS = {'Cataract-1K': 'https://doi.org/10.1038/s41597-024-03193-4',
         'Cataract-101': 'https://ftp.itec.aau.at/datasets/ovid/cat-101/index.html',
         'Cataract-LMM': 'https://mjahmadee.github.io/Cataract-LMM/'}


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--deposit', required=True, help='the downloaded deposit folder (has json/ and video_manifest.csv)')
    ap.add_argument('--sources', required=True, help='folder with the source videos (searched recursively)')
    ap.add_argument('--out', required=True, help='data folder to create, e.g. opencompass/data/surgent')
    ap.add_argument('--verify', choices=['sha256', 'size', 'none'], default='sha256')
    ap.add_argument('--link', action='store_true')
    ap.add_argument('--allow-missing', action='store_true')
    a = ap.parse_args()
    deposit, out = Path(a.deposit), Path(a.out)
    if not shutil.which('ffmpeg'):
        sys.exit('ffmpeg not found: install it first (e.g. conda install -c conda-forge ffmpeg, or apt install ffmpeg)')

    # 1. JSON files
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted((deposit / 'json').glob('*.json')):
        shutil.copyfile(f, out / f.name)
    print(f'1/3 copied {len(list((deposit / "json").glob("*.json")))} JSON files to {out}')

    # 2. find and verify the source videos
    index = prepare_media.find_videos(a.sources)
    rows = [r for r in csv.DictReader(open(deposit / 'video_manifest.csv')) if r['kind'].startswith('full')]
    missing, bad = {}, []
    for i, r in enumerate(rows, 1):
        name = Path(r['file']).name
        if name not in index:
            missing.setdefault(r['source_dataset'], []).append(name)
            continue
        p = index[name]
        if a.verify != 'none' and Path(p).stat().st_size != int(r['size_bytes']):
            bad.append((name, 'size'))
        elif a.verify == 'sha256':
            if sha256(p) != r['sha256']:
                bad.append((name, 'sha256'))
            if i % 25 == 0:
                print(f'   verified {i}/{len(rows)}', flush=True)
    print(f'2/3 {len(rows) - sum(map(len, missing.values()))}/{len(rows)} full videos found, {len(bad)} do not match the checksums')
    for ds, names in missing.items():
        print(f'    missing from {ds}: {len(names)} files, e.g. {names[:3]}  ->  {LINKS[ds]}')
    for name, why in bad[:10]:
        print(f'    MISMATCH ({why}): {name}  (not the original file; re-download it from its source)')
    if bad:
        sys.exit('stopping: fix the mismatching files first')
    if missing and not a.allow_missing:
        sys.exit('stopping: some videos are missing (use --allow-missing to continue without them)')

    # 3. media folder
    sys.argv = ['prepare_media.py', '--data', str(deposit / 'json'), '--videos', a.sources, '--out', str(out)] + (['--link'] if a.link else [])
    prepare_media.main()
    print(f'3/3 done. Run the benchmark with data in {out} (see docs/GUIDE.md).')


if __name__ == '__main__':
    main()
