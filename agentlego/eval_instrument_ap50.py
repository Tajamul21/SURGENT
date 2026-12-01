"""Standalone InstrumentDetection reliability: AP50 of the tool's Grounding DINO detector on Cataract-LMM instrument boxes.

  CUDA_VISIBLE_DEVICES=<gpu> python eval_instrument_ap50.py --n 600 --out ap50_results.json

The tool is run as the agents run it: the default instrument list (CATARACT_INSTRUMENTS) as the text prompt, the
tool's thresholds (box 0.3, text 0.25). A second pass with box threshold 0.05 gives the AP of the detector itself.
Ground truth: Cataract-LMM 2_Instance_Segmentation COCO boxes; the 10 instrument classes (Cornea and Pupil left out).
"""
import argparse
import collections
import io
import json
import os
import random
import sys
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surgical_tools as ST  # noqa: E402

ROOT = os.path.expanduser('<data_root>/datasets/Cataract-LMM/2_Instance_Segmentation/annotations/coco_json')
TOOL2GT = [   # tool label (longest match first) -> dataset class
    ('irrigation aspiration handpiece', 'IA-Handpiece'), ('phacoemulsification handpiece', 'Phaco-Handpiece'),
    ('capsulorhexis forceps', 'Cap-Forceps'), ('lens injector', 'Lens-Injector'), ('micromanipulator', 'Second-Instrument'),
    ('cystotome', 'Cap-Cystotome'), ('keratome', 'Primary-Knife'), ('cannula', 'Cannula'), ('spatula', 'Second-Instrument'),
    ('forceps', 'Forceps'), ('knife', 'Secondary-Knife'), ('handpiece', 'Phaco-Handpiece'),
]
GT_CLASSES = ['Cannula', 'Cap-Cystotome', 'Cap-Forceps', 'Forceps', 'IA-Handpiece', 'Lens-Injector', 'Phaco-Handpiece',
              'Primary-Knife', 'Second-Instrument', 'Secondary-Knife']


def to_class(label):
    label = label.lower()
    return next((c for k, c in TOOL2GT if k in label), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=600)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='ap50_results.json')
    ap.add_argument('--per-class', action='store_true', help='prompt one instrument name at a time (as an agent asking for a named instrument)')
    args = ap.parse_args()
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    coco = COCO(os.path.join(ROOT, '_annotations.coco.json'))
    name2id = {c['name']: c['id'] for c in coco.loadCats(coco.getCatIds())}
    keep_ids = [name2id[c] for c in GT_CLASSES]
    imgs = [i for i in coco.getImgIds() if coco.getAnnIds(imgIds=i, catIds=keep_ids)]
    random.Random(args.seed).shuffle(imgs)
    imgs = sorted(imgs[:args.n])
    zf = zipfile.ZipFile(os.path.join(ROOT, 'images', 'images.zip'))
    members = {os.path.basename(n): n for n in zf.namelist()}
    device = ST._device('cuda')
    results = {}
    for tag, thr in (('tool', 0.3), ('detector', 0.05)):
        dets = []
        for n, iid in enumerate(imgs):
            info = coco.loadImgs(iid)[0]
            img = Image.open(io.BytesIO(zf.read(members[info['file_name']]))).convert('RGB')
            prompts = [[k] for k, _ in TOOL2GT if k != 'handpiece'] if args.per_class else [ST.CATARACT_INSTRUMENTS]
            for pr in prompts:
                for label, score, (x1, y1, x2, y2) in ST.detect(img, pr, device, box_threshold=thr):
                    c = to_class(pr[0]) if args.per_class else to_class(label)
                    if c:
                        dets.append(dict(image_id=iid, category_id=name2id[c], bbox=[x1, y1, x2 - x1, y2 - y1], score=score))
            if n % 100 == 0:
                print(tag, n, len(dets), flush=True)
        out = dict(n_images=len(imgs), n_detections=len(dets))
        if dets:
            E = COCOeval(coco, coco.loadRes(dets), 'bbox')
            E.params.imgIds, E.params.catIds = imgs, keep_ids
            E.params.iouThrs = np.array([0.5])
            E.evaluate(); E.accumulate(); E.summarize()
            prec = E.eval['precision'][0, :, :, 0, -1]          # [recall, class] at IoU 0.5, all areas, maxDets 100
            per = {}
            for j, cid in enumerate(keep_ids):
                p = prec[:, j]
                per[GT_CLASSES[j]] = round(100 * float(np.mean(p[p > -1])), 1) if (p > -1).any() else None
            out.update(AP50=round(float(np.mean([v for v in per.values() if v is not None])), 1), per_class=per,
                       n_gt=dict(collections.Counter(coco.loadCats(a['category_id'])[0]['name']
                                                     for a in coco.loadAnns(coco.getAnnIds(imgIds=imgs, catIds=keep_ids)))))
        results[tag] = out
        print(tag, json.dumps(out), flush=True)
    json.dump(results, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
