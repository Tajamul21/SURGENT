"""Cataract-surgery video tools for surgent.

Load after benchmark.py so the tools here replace the general versions of the same
name (VideoClip, ImageDescription, RegionAttributeDescription,
VideoDescription, CountGivenObject):

    ./start_surgical_tools.sh [qwen|gpt] [port]

Nothing is trained; every model is used zero-shot.
  * VLM tools call an OpenAI-compatible server. Pick the backend with
    TOOL_VLM=qwen (default: Qwen3-VL-32B via lmdeploy on port 12581) or
    TOOL_VLM=gpt (GPT-6 Astra via the API gateway, key from GPT_ASTRA_KEY) or
    TOOL_VLM=luna (GPT-5.6 Luna via the gateway, key from LUNA_KEY, reasoning effort TOOL_VLM_REASONING=low).
    TOOL_VLM_BASE / TOOL_VLM_MODEL / TOOL_VLM_KEY override the preset. A base
    URL ending in /responses uses the OpenAI Responses API.
  * Detection: Grounding DINO (TOOL_GDINO_MODEL). Masks: SAM (TOOL_SAM_MODEL).
    Optical flow: torchvision RAFT.
Videos are passed as file paths (str); images as ImageIO, like the general tools.
"""
import base64
import hashlib
import io
import json
import math
import os
import re
import tempfile
import threading
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from agentlego.tools.base import BaseTool
from agentlego.types import Annotated, ImageIO, Info
from agentlego.utils import parse_multi_float

CATARACT_PHASES = [
    'Incision',
    'Viscous agent injection',
    'Rhexis',
    'Hydrodissection',
    'Phacoemulsification',
    'Irrigation and aspiration',
    'Capsule polishing',
    'Lens implant setting-up',
    'Viscous agent removal',
    'Tonifying and antibiotics',
    'Idle',
]

CATARACT_INSTRUMENTS = [
    'keratome', 'cannula', 'cystotome', 'capsulorhexis forceps',
    'phacoemulsification handpiece', 'irrigation aspiration handpiece',
    'spatula', 'lens injector', 'micromanipulator', 'knife', 'forceps',
]

LIMBUS_MM = 11.7  # average adult horizontal corneal diameter (white-to-white)

OUTPUT_DIR = os.getenv('SURGENT_TOOL_OUTPUT_DIR',
                       os.path.join(tempfile.gettempdir(), 'surgent_tools'))

_MODELS = {}  # shared model cache: (kind, name, device) -> objects


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _device(device) -> str:
    import torch
    if isinstance(device, str) and device not in ('', 'auto'):
        return device
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _out_path(prefix: str, ext: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return os.path.join(OUTPUT_DIR,
                        f'{prefix}_{time.time_ns() % 10**12}.{ext}')


def _video_path(video) -> str:
    path = video.to_path() if hasattr(video, 'to_path') else str(video).strip()
    path = path.strip('`\'" ')
    if not os.path.exists(path):
        raise FileNotFoundError(f'Video not found: {path}')
    return path


def _video_meta(path: str) -> Tuple[float, int, float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, frames, frames / fps


def _window(path: str, start: Optional[float],
            end: Optional[float]) -> Tuple[float, float, float]:
    """Clamp an optional [start, end] window to the video; returns duration."""
    _, _, duration = _video_meta(path)
    start = 0.0 if start is None else max(0.0, float(start))
    end = duration if end is None else min(duration, float(end))
    if end <= start:
        raise ValueError(f'Invalid window {start:.1f}-{end:.1f}s; the video '
                         f'is {duration:.1f}s long.')
    return start, end, duration


def _sample_times(start: float, end: float, n: int) -> List[float]:
    step = (end - start) / n
    return [round(start + step * (i + 0.5), 2) for i in range(n)]


def _read_frames(path: str, times: Sequence[float]) -> List[np.ndarray]:
    """RGB frames at the given times (seconds)."""
    fps, frames, _ = _video_meta(path)
    cap = cv2.VideoCapture(path)
    out = []
    for t in times:
        idx = min(max(int(round(t * fps)), 0), max(frames - 1, 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f'Cannot read frame at {t:.2f}s of {path}')
        out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def _to_pil(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert('RGB')
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert('RGB')
    return image.to_pil().convert('RGB')


def _segments(times: Sequence[float], labels: Sequence, start: float,
              end: float) -> List[Tuple[object, float, float]]:
    """Merge per-sample labels into (label, seg_start, seg_end) runs.

    Boundaries are placed halfway between neighbouring samples.
    """
    segs = []
    for i, (t, lab) in enumerate(zip(times, labels)):
        lo = start if i == 0 else (times[i - 1] + t) / 2
        hi = end if i == len(times) - 1 else (t + times[i + 1]) / 2
        if segs and segs[-1][0] == lab:
            segs[-1][2] = hi
        else:
            segs.append([lab, lo, hi])
    return [tuple(s) for s in segs]


def _parse_json(text: str):
    """First JSON array/object in a model reply."""
    text = re.sub(r'```(?:json)?', '', text)
    for pattern in (r'\[.*\]', r'\{.*\}'):
        m = re.search(pattern, text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
    raise ValueError(f'Could not parse JSON from the model reply: {text[:300]}')


# --------------------------------------------------------------------------
# Tool VLM client (OpenAI-compatible)
# --------------------------------------------------------------------------

def _image_url(image, max_side: int) -> str:
    img = _to_pil(image)
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


# Tool VLM backends, chosen with TOOL_VLM=qwen|gpt when the tool server starts.
# TOOL_VLM_BASE / TOOL_VLM_MODEL / TOOL_VLM_KEY override the preset's values.
VLM_PRESETS = {
    'qwen': dict(base='http://localhost:12581/v1',
                 model='qwen3-vl-32b-instruct', key_env=()),
    'gpt': dict(base=os.environ.get('SURGENT_API_URL', 'https://api.openai.com/v1/responses'),
                model='openai/gpt-6-astra',
                key_env=('GPT_ASTRA_KEY', 'OPENAI_API_KEY')),
    # GPT-5.6 Luna is a reasoning model: low effort keeps reasoning from using up max_output_tokens.
    'luna': dict(base=os.environ.get('SURGENT_API_URL', 'https://api.openai.com/v1/responses'),
                 model='openai/gpt-5.6-luna', reasoning='low',
                 key_env=('LUNA_KEY',)),
}



def _with_context(prompt: str, context: Optional[str]) -> str:
    """Prefix a tool-VLM prompt with the caller's task context and question.

    The agent fills `context` automatically (task description + the question it is answering), so the VLM
    knows what it is looking at and what matters, instead of describing the scene blind.
    """
    if not context or not str(context).strip():
        return prompt
    return ('Context for this request (from the agent using this tool):\n'
            f'{str(context).strip()}\n\n'
            'Use this context to decide what to look for. Report only what the images show; when something '
            'relevant to the question cannot be determined from them, say so explicitly. Do not choose answer '
            'options.\n\n' + prompt)

def vlm_chat(prompt: str,
             images: Sequence[Tuple[Optional[str], object]] = (),
             max_tokens: int = 2048) -> str:
    """Ask the tool VLM. `images` is a list of (caption or None, image)."""
    import requests
    preset = VLM_PRESETS[os.getenv('TOOL_VLM', 'qwen').lower()]
    base = os.getenv('TOOL_VLM_BASE', preset['base']).rstrip('/')
    model = os.getenv('TOOL_VLM_MODEL', preset['model'])
    key = os.getenv('TOOL_VLM_KEY') or next(
        (os.getenv(k) for k in preset['key_env'] if os.getenv(k)), 'EMPTY')
    max_side = int(os.getenv('TOOL_VLM_MAX_SIDE', '768'))
    use_responses = base.endswith('/responses')

    text_type = 'input_text' if use_responses else 'text'
    content = []
    for caption, img in images:
        if caption:
            content.append({'type': text_type, 'text': caption})
        url = _image_url(img, max_side)
        content.append({'type': 'input_image', 'image_url': url}
                       if use_responses else
                       {'type': 'image_url', 'image_url': {'url': url}})
    content.append({'type': text_type, 'text': prompt})

    if use_responses:
        url = base
        data = dict(model=model, max_output_tokens=max_tokens,
                    input=[{'role': 'user', 'content': content}])
        effort = os.getenv('TOOL_VLM_REASONING', preset.get('reasoning'))
        if effort:
            data['reasoning'] = {'effort': effort}
    else:
        url = base + '/chat/completions'
        data = dict(model=model, max_tokens=max_tokens, temperature=0,
                    messages=[{'role': 'user', 'content': content}])

    last_error = None
    for _ in range(3):
        try:
            resp = requests.post(
                url, json=data, timeout=600,
                headers={'Authorization': f'Bearer {key}'})
            reply = resp.json()
        except Exception as e:  # network / JSON errors: retry
            last_error = e
            time.sleep(2)
            continue
        if use_responses:
            texts = [c.get('text', '') for o in reply.get('output', [])
                     if o.get('type') == 'message'
                     for c in o.get('content', [])
                     if c.get('type') == 'output_text']
            if texts:
                return ''.join(texts).strip()
        elif reply.get('choices'):
            return (reply['choices'][0]['message'].get('content') or '').strip()
        last_error = RuntimeError(f'VLM error: {str(reply)[:300]}')
        time.sleep(2)
    raise RuntimeError(f'Tool VLM request failed: {last_error}')


def _frame_labels(path: str, start: float, end: float, n: int,
                  instruction: str, chunk: int = 16):
    """Ask the VLM one question per sampled frame.

    Returns (times, answers) where answers[i] is the "answer" field the model
    gave for the frame at times[i] (None if it skipped one).
    """
    times = _sample_times(start, end, n)
    frames = _read_frames(path, times)
    answers = [None] * n
    for lo in range(0, n, chunk):
        idx = list(range(lo, min(lo + chunk, n)))
        images = [(f'Frame at t={times[i]:.1f}s:', frames[i]) for i in idx]
        prompt = (instruction + '\nReply with only a JSON list with one item '
                  'per frame, in order: [{"t": <seconds>, "answer": ...}, ...]')
        reply = _parse_json(vlm_chat(prompt, images))
        if isinstance(reply, dict):
            reply = reply.get('frames', [reply])
        for j, item in zip(idx, reply):
            answers[j] = item.get('answer') if isinstance(item, dict) else item
    return times, answers


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('true', 'yes', '1', 'y')


# --------------------------------------------------------------------------
# Detection / segmentation / flow models
# --------------------------------------------------------------------------

def _gdino(device: str):
    name = os.getenv('TOOL_GDINO_MODEL', 'IDEA-Research/grounding-dino-base')
    key = ('gdino', name, device)
    if key not in _MODELS:
        from transformers import (AutoModelForZeroShotObjectDetection,
                                  AutoProcessor)
        processor = AutoProcessor.from_pretrained(name)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(name)
        _MODELS[key] = (processor, model.to(device).eval())
    return _MODELS[key]


def detect(image, labels: Sequence[str], device: str,
           box_threshold: float = 0.3, text_threshold: float = 0.25):
    """Grounding DINO boxes: list of (label, score, (x1, y1, x2, y2))."""
    import torch
    from torchvision.ops import nms
    processor, model = _gdino(device)
    img = _to_pil(image)
    text = '. '.join(l.strip().lower() for l in labels if l.strip()) + '.'
    inputs = processor(images=img, text=text, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    res = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, box_threshold=box_threshold,
        text_threshold=text_threshold, target_sizes=[img.size[::-1]])[0]
    boxes, scores = res['boxes'].cpu(), res['scores'].cpu()
    names = [l if l else 'object' for l in res['labels']]
    found = []
    for name in sorted(set(names)):
        sel = [i for i, l in enumerate(names) if l == name]
        keep = nms(boxes[sel], scores[sel], 0.5).tolist()
        for k in keep:
            i = sel[k]
            found.append((name, float(scores[i]),
                          tuple(int(round(v)) for v in boxes[i].tolist())))
    return sorted(found, key=lambda x: -x[1])


def _sam(device: str):
    name = os.getenv('TOOL_SAM_MODEL', 'facebook/sam-vit-huge')
    key = ('sam', name, device)
    if key not in _MODELS:
        from transformers import SamModel, SamProcessor
        _MODELS[key] = (SamProcessor.from_pretrained(name),
                        SamModel.from_pretrained(name).to(device).eval())
    return _MODELS[key]


def sam_masks(image, device: str, box=None, point=None):
    """SAM's 3 candidate masks for a box or a positive point prompt.

    Returns a list of (bool HxW mask, predicted IoU).
    """
    import hashlib
    import torch
    processor, model = _sam(device)
    img = _to_pil(image)
    kwargs = ({'input_boxes': [[list(box)]]} if box is not None else
              {'input_points': [[list(point)]]})
    inputs = processor(img, return_tensors='pt', **kwargs).to(device)
    # Encoding the image is the expensive part; reuse it across prompts.
    digest = hashlib.md5(img.tobytes()).hexdigest()
    cache = _MODELS.setdefault(('sam_embedding', device), {})
    with torch.no_grad():
        if digest not in cache:
            cache.clear()
            cache[digest] = model.get_image_embeddings(inputs['pixel_values'])
        prompt = {k: v for k, v in inputs.items() if k != 'pixel_values'}
        outputs = model(image_embeddings=cache[digest], **{
            k: v for k, v in prompt.items()
            if k not in ('original_sizes', 'reshaped_input_sizes')})
    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs['original_sizes'].cpu(),
        inputs['reshaped_input_sizes'].cpu())[0][0]
    ious = outputs.iou_scores[0, 0].cpu().tolist()
    return [(masks[i].numpy().astype(bool), ious[i]) for i in range(len(ious))]


def _raft(device: str):
    key = ('raft', 'large', device)
    if key not in _MODELS:
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        weights = Raft_Large_Weights.DEFAULT
        _MODELS[key] = (raft_large(weights=weights).to(device).eval(),
                        weights.transforms())
    return _MODELS[key]


# Zero-shot detectors don't know eye anatomy well (e.g. "pupil" often boxes
# the whole eye), so each structure is chosen among several SAM candidates
# (from detector boxes for related phrases and a point at the image center,
# where the eye is in surgical videos) by anatomical plausibility.
STRUCTURES = {
    # phrases, min/max area as a fraction of the image, may touch the border
    'pupil': (['pupil', 'lens', 'iris'], 0.02, 0.45, False),
    'capsulorhexis': (['circular opening in the lens capsule', 'pupil',
                       'lens'], 0.01, 0.40, False),
    'lens': (['lens', 'pupil'], 0.02, 0.45, False),
    'limbus': (['iris', 'cornea', 'eye'], 0.10, 0.90, True),
}
STRUCTURES['rhexis'] = STRUCTURES['capsulorhexis']
STRUCTURES['iris'] = STRUCTURES['cornea'] = STRUCTURES['limbus']


def _candidates(image, phrases, device: str):
    """SAM masks from detector boxes for `phrases` and a center point."""
    img = _to_pil(image)
    out = sam_masks(img, device, point=(img.width / 2, img.height / 2))
    boxes = []
    for _, score, box in detect(img, phrases, device, box_threshold=0.15):
        if all(max(abs(a - b) for a, b in zip(box, o)) > 10 for o in boxes):
            boxes.append(box)
    for box in boxes[:5]:
        out += sam_masks(img, device, box=box)
    return out


def _border_fraction(mask: np.ndarray) -> float:
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return float(edge.mean())


def _pick_structure(image, structure: str, device: str, inside=None):
    """Best (mask, stats, plausibility) for `structure`, or raises.

    `inside`: (center, diameter) of the pupil; the limbus must share its
    center and be larger.
    """
    key = structure.strip().lower()
    if key not in STRUCTURES:
        raise ValueError(f'Unsupported structure "{structure}"; use one of: '
                         + ', '.join(sorted(STRUCTURES)))
    phrases, lo, hi, border_ok = STRUCTURES[key]
    best = None
    for mask, iou in _candidates(image, phrases, device):
        if not lo <= mask.sum() / mask.size <= hi:
            continue
        if not border_ok and _border_fraction(mask) > 0.02:
            continue
        try:
            s = _mask_stats(mask, ignore_border=border_ok)
        except ValueError:
            continue
        # Pupil/limbus are near-elliptical even when instruments cover part
        # of them; reject elongated or ragged regions.
        if s['roundness'] < 0.7 or (not border_ok and s['solidity'] < 0.85):
            continue
        if inside is not None:
            (pcx, pcy), pd = inside
            off = math.dist(s['center'], (pcx, pcy))
            if not 1.2 * pd <= s['diameter_px'] <= 3.0 * pd or \
                    off > 0.25 * s['diameter_px']:
                continue
        score = s['roundness'] * iou
        if best is None or score > best[2]:
            best = (mask, s, score)
    if best is None:
        raise ValueError(f'Could not find a plausible "{structure}" in the '
                         'image.')
    return best


def _limbus_px(image, device: str, pupil=None) -> Optional[float]:
    """Limbus (corneal) diameter in pixels, if found."""
    try:
        _, s, _ = _pick_structure(image, 'limbus', device, inside=pupil)
    except ValueError:
        return None
    return s['diameter_px']


def _mask_stats(mask: np.ndarray, ignore_border: bool = False) -> dict:
    """Shape statistics of the largest region of `mask`.

    With ignore_border, the size comes from an ellipse fitted to the contour
    points away from the image border, so a disk cut off by the frame (like
    the limbus) is still measured at its full size.
    """
    m = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError('Empty mask.')
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    perimeter = float(cv2.arcLength(c, True))
    (ex, ey), radius = cv2.minEnclosingCircle(c)
    pts = c.reshape(-1, 2)
    if ignore_border:
        h, w = mask.shape
        inner = (pts[:, 0] > 1) & (pts[:, 0] < w - 2) & \
                (pts[:, 1] > 1) & (pts[:, 1] < h - 2)
        pts = pts[inner]
    if len(pts) < 5:
        raise ValueError('Too few contour points to fit a shape.')
    (cx, cy), (a, b), _ = cv2.fitEllipse(pts.reshape(-1, 1, 2))
    major, minor = max(a, b), min(a, b)
    if ignore_border:
        diameter = (major + minor) / 2
        circularity = minor / major if major else 0.0
    else:
        diameter = 2 * math.sqrt(area / math.pi)
        circularity = (4 * math.pi * area / perimeter**2) if perimeter else 0.0
    hull = cv2.contourArea(cv2.convexHull(c))
    return dict(area_px=area, diameter_px=diameter,
                enclosing_diameter_px=2 * radius,
                ellipse_axes_px=(major, minor),
                circularity=min(circularity, 1.0),
                roundness=minor / major if major else 0.0,
                solidity=area / hull if hull else 0.0,
                center=(round(cx), round(cy)))


def _overlay(image, mask: np.ndarray, color=(0, 255, 0)) -> str:
    img = np.array(_to_pil(image)).copy()
    img[mask] = (0.5 * img[mask] + 0.5 * np.array(color)).astype(np.uint8)
    path = _out_path('mask', 'png')
    Image.fromarray(img).save(path)
    return path


def _fmt_box(box) -> str:
    return '({}, {}, {}, {})'.format(*box)


# --------------------------------------------------------------------------
# Temporal tools
# --------------------------------------------------------------------------

class VideoClip(BaseTool):
    """Cut a clip from a video and return the clip's file path.

    Replaces the general VideoClip, which returns the clip as a video object that
    reaches the agent as raw base64 text.
    """
    default_desc = ('Cuts the part of a video between start_time and end_time '
                    '(seconds) and returns the file path of the new clip.')

    def apply(
        self,
        video: Annotated[str, Info('Path of the video file')],
        start_time: Annotated[float, Info('Clip start in seconds')],
        end_time: Annotated[float, Info('Clip end in seconds')],
    ) -> Annotated[str, Info('Path of the clip and its duration')]:
        path = _video_path(video)
        start, end, _ = _window(path, start_time, end_time)
        fps, frames, _ = _video_meta(path)
        cap = cv2.VideoCapture(path)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = _out_path('clip', 'mp4')
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'),
                              fps, (w, h))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        for _ in range(int(start * fps), min(int(end * fps), frames)):
            ok, frame = cap.read()
            if not ok:
                break
            out.write(frame)
        cap.release()
        out.release()
        return (f'Clip of {start:.1f}-{end:.1f}s ({end - start:.1f}s) saved '
                f'at {out_path}')


class KeyFrame(BaseTool):
    default_desc = ('Returns the video frame at the given time (seconds) as '
                    'an image.')

    def apply(
        self,
        video: Annotated[str, Info('Path of the video file')],
        time: Annotated[float, Info('Time of the frame in seconds')],
    ) -> ImageIO:
        path = _video_path(video)
        _, _, duration = _video_meta(path)
        if not 0 <= float(time) <= duration:
            raise ValueError(f'time must be within 0-{duration:.1f}s.')
        return ImageIO(_read_frames(path, [float(time)])[0])


class PhaseRecognition(BaseTool):
    default_desc = ('Recognizes the cataract surgery phases in a video (or in '
                    'the window start_time-end_time) and returns each phase '
                    'with its start and end time in seconds.')

    def __init__(self, num_frames: int = 48, toolmeta=None):
        super().__init__(toolmeta=toolmeta)
        self.num_frames = num_frames

    def apply(
        self,
        video: Annotated[str, Info('Path of the video file')],
        start_time: Annotated[Optional[float],
                              Info('Window start in seconds')] = None,
        end_time: Annotated[Optional[float],
                            Info('Window end in seconds')] = None,
        context: Annotated[Optional[str],
                           Info('Task context and the question being answered '
                                '(filled in by the agent)')] = None,
    ) -> Annotated[str, Info('Phase segments with start/end times')]:
        path = _video_path(video)
        start, end, duration = _window(path, start_time, end_time)
        phases = ', '.join(f'"{p}"' for p in CATARACT_PHASES)
        instruction = (
            'These are frames, in time order, from a cataract surgery video. '
            f'For each frame, give its surgical phase, exactly one of: {phases}. '
            'Use "Idle" when no instrument is inside the eye.')
        times, answers = _frame_labels(path, start, end, self.num_frames,
                                       _with_context(instruction, context))
        canonical = {p.lower(): p for p in CATARACT_PHASES}
        labels = [canonical.get(str(a).strip().lower(), 'Unknown')
                  for a in answers]
        segs = _segments(times, labels, start, end)
        step = (end - start) / self.num_frames
        lines = [f'Video duration: {duration:.1f}s. Phases in '
                 f'{start:.1f}-{end:.1f}s (one sample every {step:.1f}s):']
        lines += [f'- {lab}: {lo:.1f}-{hi:.1f}s' for lab, lo, hi in segs]
        return '\n'.join(lines)


class TemporalGrounding(BaseTool):
    default_desc = ('Finds when something described in text happens in a '
                    'video (or in the window start_time-end_time). Returns the '
                    'matching time spans in seconds. Call again with a '
                    'narrower window for more precise boundaries.')

    def __init__(self, num_frames: int = 32, toolmeta=None):
        super().__init__(toolmeta=toolmeta)
        self.num_frames = num_frames

    def apply(
        self,
        video: Annotated[str, Info('Path of the video file')],
        query: Annotated[str, Info('What to find, e.g. "the lens is injected"')],
        start_time: Annotated[Optional[float],
                              Info('Window start in seconds')] = None,
        end_time: Annotated[Optional[float],
                            Info('Window end in seconds')] = None,
        context: Annotated[Optional[str],
                           Info('Task context and the question being answered '
                                '(filled in by the agent)')] = None,
    ) -> Annotated[str, Info('Matching time spans')]:
        path = _video_path(video)
        start, end, duration = _window(path, start_time, end_time)
        instruction = ('These are frames, in time order, from a surgery video. '
                       f'For each frame, answer true if it shows: "{query}", '
                       'otherwise false.')
        times, answers = _frame_labels(path, start, end, self.num_frames,
                                       _with_context(instruction, context))
        hits = [_as_bool(a) for a in answers]
        spans = [(lo, hi) for lab, lo, hi in
                 _segments(times, hits, start, end) if lab]
        step = (end - start) / self.num_frames
        head = (f'Video duration: {duration:.1f}s. Searched {start:.1f}-'
                f'{end:.1f}s (one sample every {step:.1f}s).')
        if not spans:
            return head + f' "{query}" was not found.'
        return head + f' "{query}" occurs at: ' + ', '.join(
            f'{lo:.1f}-{hi:.1f}s' for lo, hi in spans)


class EventDetection(BaseTool):
    default_desc = ('Checks whether an intraoperative event or complication '
                    '(e.g. iris prolapse, posterior capsule rupture, '
                    'bleeding) happens in a video (or in the window '
                    'start_time-end_time), and when.')

    def __init__(self, num_frames: int = 48, toolmeta=None):
        super().__init__(toolmeta=toolmeta)
        self.num_frames = num_frames

    def apply(
        self,
        video: Annotated[str, Info('Path of the video file')],
        event: Annotated[str, Info('The event to look for')],
        start_time: Annotated[Optional[float],
                              Info('Window start in seconds')] = None,
        end_time: Annotated[Optional[float],
                            Info('Window end in seconds')] = None,
        context: Annotated[Optional[str],
                           Info('Task context and the question being answered '
                                '(filled in by the agent)')] = None,
    ) -> Annotated[str, Info('Whether the event occurs, and when')]:
        path = _video_path(video)
        start, end, _ = _window(path, start_time, end_time)
        instruction = ('These are frames, in time order, from a cataract '
                       'surgery video. For each frame, answer true only if the '
                       f'following event is clearly visible: "{event}". '
                       'Otherwise false.')
        times, answers = _frame_labels(path, start, end, self.num_frames,
                                       _with_context(instruction, context))
        hits = [_as_bool(a) for a in answers]
        spans = [(lo, hi) for lab, lo, hi in
                 _segments(times, hits, start, end) if lab]
        if not spans:
            return (f'"{event}" was not detected in {start:.1f}-{end:.1f}s.')
        return (f'"{event}" detected at: ' +
                ', '.join(f'{lo:.1f}-{hi:.1f}s' for lo, hi in spans))


class VideoDescription(BaseTool):
    default_desc = ('Describes what happens in a video (or in the window '
                    'start_time-end_time) over time.')

    def __init__(self, num_frames: int = 16, toolmeta=None):
        super().__init__(toolmeta=toolmeta)
        self.num_frames = num_frames

    def apply(
        self,
        video: Annotated[str, Info('Path of the video file')],
        start_time: Annotated[Optional[float],
                              Info('Window start in seconds')] = None,
        end_time: Annotated[Optional[float],
                            Info('Window end in seconds')] = None,
        context: Annotated[Optional[str],
                           Info('Task context and the question being answered '
                                '(filled in by the agent)')] = None,
    ) -> Annotated[str, Info('Description of the video')]:
        path = _video_path(video)
        start, end, duration = _window(path, start_time, end_time)
        times = _sample_times(start, end, self.num_frames)
        images = [(f'Frame at t={t:.1f}s:', f)
                  for t, f in zip(times, _read_frames(path, times))]
        reply = vlm_chat(_with_context('These are frames, in time order, from a surgery '
                                       'video. Describe what happens over time, with '
                                       'timestamps.', context), images)
        return f'Video duration: {duration:.1f}s. {start:.1f}-{end:.1f}s: {reply}'


# --------------------------------------------------------------------------
# Perception tools
# --------------------------------------------------------------------------

class ImageDescription(BaseTool):
    default_desc = 'Returns a detailed description of the input image.'

    def apply(
        self,
        image: ImageIO,
        context: Annotated[Optional[str],
                           Info('Task context and the question being answered '
                                '(filled in by the agent)')] = None,
    ) -> str:
        return vlm_chat(_with_context('Describe the image in detail.', context),
                        [(None, image)])


class RegionAttributeDescription(BaseTool):
    default_desc = 'Describes an attribute of a region of the input image.'

    def apply(
        self,
        image: ImageIO,
        bbox: Annotated[str, Info('The bbox coordinate in the format of '
                                  '`(x1, y1, x2, y2)`')],
        attribute: Annotated[str, Info('The attribute to describe')],
        context: Annotated[Optional[str],
                           Info('Task context and the question being answered '
                                '(filled in by the agent)')] = None,
    ) -> str:
        x1, y1, x2, y2 = (int(v) for v in parse_multi_float(bbox))
        img = _to_pil(image)
        pad_x, pad_y = (x2 - x1) // 10, (y2 - y1) // 10
        crop = img.crop((max(0, x1 - pad_x), max(0, y1 - pad_y),
                         min(img.width, x2 + pad_x), min(img.height, y2 + pad_y)))
        return vlm_chat(_with_context(f'Describe the {attribute} of the main object in '
                                      'this image region. Be concise.', context),
                        [(None, crop)])


class InstrumentDetection(BaseTool):
    default_desc = ('Detects surgical instruments in an image and returns each '
                    'with a confidence score and bbox (x1, y1, x2, y2). '
                    'Optionally give the instrument names to look for, '
                    'separated by commas.')

    def __init__(self, device='cuda', toolmeta=None):
        super().__init__(toolmeta=toolmeta)
        self.device = device

    def setup(self):
        self.device = _device(self.device)
        _gdino(self.device)

    def apply(
        self,
        image: ImageIO,
        instruments: Annotated[Optional[str],
                               Info('Instrument names, comma separated')] = None,
    ) -> Annotated[str, Info('Detected instruments with scores and bboxes')]:
        labels = ([s for s in instruments.split(',') if s.strip()]
                  if instruments else CATARACT_INSTRUMENTS)
        found = detect(image, labels, self.device)
        if not found:
            return 'No instruments detected.'
        return '\n'.join(f'{name} score={score:.2f} bbox={_fmt_box(box)}'
                         for name, score, box in found)


class CountGivenObject(BaseTool):
    default_desc = 'Counts the instances of the given object in the image.'

    def __init__(self, device='cuda', toolmeta=None):
        super().__init__(toolmeta=toolmeta)
        self.device = device

    def setup(self):
        self.device = _device(self.device)
        _gdino(self.device)

    def apply(
        self,
        image: ImageIO,
        text: Annotated[str, Info('The object to count')],
    ) -> int:
        return len(detect(image, [text], self.device))


class AnatomySegmentation(BaseTool):
    default_desc = ('Segments an eye structure (pupil, iris, limbus, lens, '
                    'capsulorhexis) in an image. Returns its bbox, area, '
                    'diameter and center in pixels, and the path of an image '
                    'with the mask drawn on it.')

    def __init__(self, device='cuda', toolmeta=None):
        super().__init__(toolmeta=toolmeta)
        self.device = device

    def setup(self):
        self.device = _device(self.device)
        _gdino(self.device)
        _sam(self.device)

    def apply(
        self,
        image: ImageIO,
        structure: Annotated[str, Info('pupil, iris, limbus, lens or '
                                       'capsulorhexis')],
    ) -> Annotated[str, Info('Mask statistics in pixels')]:
        mask, s, _ = _pick_structure(image, structure, self.device)
        ys, xs = np.nonzero(mask)
        box = (xs.min(), ys.min(), xs.max(), ys.max())
        return (f'{structure}: bbox={_fmt_box(box)} area={s["area_px"]:.0f}px '
                f'diameter={s["diameter_px"]:.0f}px center={s["center"]}. '
                f'Mask overlay saved at {_overlay(image, mask)}')


# --------------------------------------------------------------------------
# Measurement tools
# --------------------------------------------------------------------------

class Measure(BaseTool):
    default_desc = ('Measures an eye structure (pupil, capsulorhexis, lens, '
                    'iris) in an image: diameter, circularity (1 = perfect '
                    'circle) and area, in pixels and in millimeters using the '
                    f'limbus (about {LIMBUS_MM} mm wide) as the scale.')

    def __init__(self, device='cuda', toolmeta=None):
        super().__init__(toolmeta=toolmeta)
        self.device = device

    def setup(self):
        self.device = _device(self.device)
        _gdino(self.device)
        _sam(self.device)

    def apply(
        self,
        image: ImageIO,
        structure: Annotated[str, Info('pupil, capsulorhexis, lens or iris')],
    ) -> Annotated[str, Info('Measurements in pixels and millimeters')]:
        _, s, _ = _pick_structure(image, structure, self.device)
        # Anchor the limbus on the pupil (or on the measured structure).
        try:
            _, ps, _ = _pick_structure(image, 'pupil', self.device)
            anchor = (ps['center'], ps['diameter_px'])
        except ValueError:
            anchor = (s['center'], s['diameter_px'])
        limbus = (s['diameter_px'] if structure.strip().lower() in
                  ('limbus', 'iris', 'cornea') else
                  _limbus_px(image, self.device, pupil=anchor))
        mm = LIMBUS_MM / limbus if limbus else None

        def both(px, power=1):
            return (f'{px:.0f}px' + (f' ({px * mm**power:.2f}'
                                     f'{" mm" if power == 1 else " mm^2"})'
                                     if mm else ''))

        parts = [f'{structure}: diameter={both(s["diameter_px"])}',
                 f'max width={both(s["enclosing_diameter_px"])}']
        if 'ellipse_axes_px' in s:
            a, b = s['ellipse_axes_px']
            parts.append(f'ellipse axes={both(a)} x {both(b)}')
        parts += [f'circularity={s["circularity"]:.2f}',
                  f'area={both(s["area_px"], 2)}']
        scale = (f'Scale: limbus={limbus:.0f}px = {LIMBUS_MM} mm.' if mm else
                 'Limbus not found, so only pixel values are given.')
        return ', '.join(parts) + '. ' + scale


class ToolTracking(BaseTool):
    default_desc = ('Tracks a surgical instrument through a video window '
                    '(start_time-end_time) and returns how long it is visible, '
                    'its tip path length, average speed and idle time.')

    def __init__(self, device='cuda', sample_fps: float = 2.0,
                 max_samples: int = 120, toolmeta=None):
        super().__init__(toolmeta=toolmeta)
        self.device = device
        self.sample_fps = sample_fps
        self.max_samples = max_samples

    def setup(self):
        self.device = _device(self.device)
        _gdino(self.device)

    def apply(
        self,
        video: Annotated[str, Info('Path of the video file')],
        instrument: Annotated[str, Info('The instrument to track')],
        start_time: Annotated[float, Info('Window start in seconds')],
        end_time: Annotated[float, Info('Window end in seconds')],
    ) -> Annotated[str, Info('Tracking summary')]:
        path = _video_path(video)
        start, end, _ = _window(path, start_time, end_time)
        n = int(min(self.max_samples, max(2, (end - start) * self.sample_fps)))
        times = _sample_times(start, end, n)
        frames = _read_frames(path, times)
        h, w = frames[0].shape[:2]
        cx, cy = w / 2, h / 2
        tips = []
        for f in frames:
            found = detect(f, [instrument], self.device)
            if not found:
                tips.append(None)
                continue
            x1, y1, x2, y2 = found[0][2]
            # The tip is the box corner closest to the eye (image) center.
            tips.append(min(((x1, y1), (x1, y2), (x2, y1), (x2, y2)),
                            key=lambda p: (p[0] - cx)**2 + (p[1] - cy)**2))
        visible = [i for i, t in enumerate(tips) if t is not None]
        if not visible:
            return f'"{instrument}" was not found in {start:.1f}-{end:.1f}s.'
        step = (end - start) / n
        path_px, idle = 0.0, 0.0
        idle_speed = 0.02 * w  # px/s below which the instrument is "idle"
        for a, b in zip(visible, visible[1:]):
            d = math.dist(tips[a], tips[b])
            dt = (b - a) * step
            path_px += d
            if d / dt < idle_speed:
                idle += dt
        try:
            _, ps, _ = _pick_structure(frames[visible[0]], 'pupil',
                                       self.device)
            limbus = _limbus_px(frames[visible[0]], self.device,
                                pupil=(ps['center'], ps['diameter_px']))
        except ValueError:
            limbus = None
        mm = LIMBUS_MM / limbus if limbus else None
        vis_time = len(visible) * step
        speed = path_px / vis_time if vis_time else 0.0

        def both(px, unit=''):
            return f'{px:.0f}px{unit}' + (f' ({px * mm:.1f} mm{unit})' if mm else '')

        return (f'"{instrument}" in {start:.1f}-{end:.1f}s: visible in '
                f'{len(visible)}/{n} samples (~{vis_time:.1f}s), first seen at '
                f'{times[visible[0]]:.1f}s, last seen at {times[visible[-1]]:.1f}s. '
                f'Tip path length={both(path_px)}, average speed='
                f'{both(speed, "/s")}, idle time={idle:.1f}s.')


class MotionAnalysis(BaseTool):
    default_desc = ('Measures motion in a video window (start_time-end_time) '
                    'with optical flow: overall eye/camera movement and '
                    'instrument/tissue activity per second, the moments of '
                    'largest eye movement, and idle periods with little '
                    'activity.')

    def __init__(self, device='cuda', max_samples: int = 120, toolmeta=None):
        super().__init__(toolmeta=toolmeta)
        self.device = device
        self.max_samples = max_samples

    def setup(self):
        self.device = _device(self.device)
        _raft(self.device)

    def apply(
        self,
        video: Annotated[str, Info('Path of the video file')],
        start_time: Annotated[float, Info('Window start in seconds')],
        end_time: Annotated[float, Info('Window end in seconds')],
    ) -> Annotated[str, Info('Motion summary')]:
        import torch
        import torch.nn.functional as F
        path = _video_path(video)
        start, end, _ = _window(path, start_time, end_time)
        fps, _, _ = _video_meta(path)
        n = int(min(self.max_samples, max(1, end - start)))
        times = _sample_times(start, end, n)
        gap = 0.2  # seconds between the two frames of each pair
        pairs = _read_frames(path, [t for t0 in times for t in (t0, t0 + gap)])
        model, transforms = _raft(self.device)
        width = 384  # RAFT needs sizes divisible by 8
        glob, local = [], []
        for i in range(n):
            a, b = pairs[2 * i], pairs[2 * i + 1]
            h = int(round(a.shape[0] * width / a.shape[1] / 8) * 8)
            ta = F.interpolate(torch.from_numpy(a).permute(2, 0, 1)[None].float(),
                               size=(h, width), mode='bilinear')
            tb = F.interpolate(torch.from_numpy(b).permute(2, 0, 1)[None].float(),
                               size=(h, width), mode='bilinear')
            ta, tb = transforms(ta / 255, tb / 255)
            with torch.no_grad():
                flow = model(ta.to(self.device), tb.to(self.device))[-1][0]
            flow = flow.permute(1, 2, 0).reshape(-1, 2).cpu()
            median = flow.median(dim=0).values
            # px per second at the original frame width
            scale = a.shape[1] / width / gap
            glob.append(float(median.norm()) * scale)
            local.append(float((flow - median).norm(dim=1).mean()) * scale)
        top = sorted(range(n), key=lambda i: -glob[i])[:3]
        idle_thr = 0.25 * float(np.median(local)) if n > 2 else 0.0
        idle = [s for s in _segments(times, [l < idle_thr for l in local],
                                     start, end) if s[0] and s[2] - s[1] >= 2]
        lines = [f'Motion in {start:.1f}-{end:.1f}s ({n} samples, px/s at '
                 'full resolution).',
                 f'Eye/camera movement: mean={np.mean(glob):.0f}, '
                 f'max={max(glob):.0f}. Largest at: ' +
                 ', '.join(f'{times[i]:.1f}s ({glob[i]:.0f})' for i in top),
                 f'Instrument/tissue activity: mean={np.mean(local):.0f}, '
                 f'max={max(local):.0f} at {times[int(np.argmax(local))]:.1f}s.']
        lines.append('Idle periods: ' + (', '.join(
            f'{lo:.1f}-{hi:.1f}s' for _, lo, hi in idle) if idle else 'none'))
        return '\n'.join(lines)


# --------------------------------------------------------------------------
# Knowledge tools
# --------------------------------------------------------------------------

class _PubMed:
    """NCBI E-utilities client shared by the PubMed tools: esearch for PMIDs, efetch for abstracts.

      NCBI_API_KEY or ~/.ncbi_key   optional; 10 requests/s with a key, 3 without
      NCBI_EMAIL                    contact address NCBI asks for (sent with `tool`)
      LITSEARCH_MINDATE/MAXDATE     publication-date window (YYYY or YYYY/MM/DD), fixed so reruns find the same
                                    papers; default up to 2026/06/30
      LITSEARCH_EXCLUDE_PMIDS       file with PMIDs to leave out (e.g. papers benchmark questions were written from)
      LITSEARCH_CACHE               cache directory (default ~/.cache/surgent_pubmed); every request is cached
    """
    BASE = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
    _lock = threading.Lock()
    _last_request = 0.0

    def _init_pubmed(self, timeout):
        self.timeout = timeout
        key_file = os.path.expanduser('~/.ncbi_key')
        self.api_key = os.getenv('NCBI_API_KEY') or (
            open(key_file).read().strip() if os.path.exists(key_file) else None)
        self.email = os.getenv('NCBI_EMAIL')
        self.mindate = os.getenv('LITSEARCH_MINDATE', '1900')
        self.maxdate = os.getenv('LITSEARCH_MAXDATE', '2026/06/30')
        exclude = os.getenv('LITSEARCH_EXCLUDE_PMIDS')
        self.exclude = set(open(exclude).read().split()) if exclude else set()
        self.cache_dir = os.path.expanduser(os.getenv('LITSEARCH_CACHE', '~/.cache/surgent_pubmed'))

    def _get(self, endpoint, params):
        import requests
        params = dict(params, tool='surgent', **({'email': self.email} if self.email else {}))
        cache_key = hashlib.sha1(json.dumps([endpoint, sorted(params.items())]).encode()).hexdigest()
        path = os.path.join(self.cache_dir, cache_key + '.txt')
        if os.path.exists(path):
            return open(path, encoding='utf-8').read()
        if self.api_key:
            params['api_key'] = self.api_key   # not part of the cache key
        with _PubMed._lock:   # NCBI allows 10 requests/s with a key, 3 without
            wait = (0.11 if self.api_key else 0.35) - (time.time() - _PubMed._last_request)
            if wait > 0:
                time.sleep(wait)
            _PubMed._last_request = time.time()
        r = requests.get(self.BASE + endpoint, params=params, timeout=self.timeout)
        r.raise_for_status()
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(r.text)
        return r.text

    def _search(self, query, k):
        """Top k PMIDs (excluded ones left out) and the total number of hits."""
        res = json.loads(self._get('esearch.fcgi', dict(
            db='pubmed', term=query, retmax=k + len(self.exclude), sort='relevance', retmode='json',
            datetype='pdat', mindate=self.mindate, maxdate=self.maxdate)))['esearchresult']
        ids = [i for i in res.get('idlist', []) if i not in self.exclude][:k]
        return ids, int(res.get('count', 0))

    def _fetch(self, ids):
        import xml.etree.ElementTree as ET
        root = ET.fromstring(self._get('efetch.fcgi', dict(db='pubmed', id=','.join(ids), rettype='abstract',
                                                            retmode='xml')))
        by_id = {}
        for art in root.iter('PubmedArticle'):
            pmid = art.findtext('.//PMID', '')
            text = lambda path: ' '.join(''.join(e.itertext()).strip() for e in art.findall(path)).strip()
            year = (art.findtext('.//JournalIssue/PubDate/Year') or
                    (art.findtext('.//JournalIssue/PubDate/MedlineDate') or '')[:4])
            journal = art.findtext('.//Journal/ISOAbbreviation') or art.findtext('.//Journal/Title') or ''
            by_id[pmid] = dict(pmid=pmid, title=text('.//ArticleTitle'), year=year, journal=journal,
                               abstract=text('.//Abstract/AbstractText'))
        return [by_id[i] for i in ids if i in by_id]


class PubMedSearch(_PubMed, BaseTool):
    """Searches PubMed and answers from what it finds, in one call (formerly PubMedSearch + LiteratureSearch).
    The query may be a question or key terms. A question is turned into a PubMed query of 2-4 concepts by the tool
    LLM (the last term is dropped until PubMed finds something); key terms are searched as they are. The tool LLM
    then answers from the abstracts only, citing PMIDs, and the papers follow in GoogleSearch's numbered-snippet
    layout (the snippet is the abstract sentences sharing the most words with the query), so the agent can check
    the answer against its sources."""
    default_desc = ('The tool searches PubMed (biomedical literature) for the input question or key terms. It '
                    'returns a short answer drawn only from the abstracts it found, citing PMIDs (or says the '
                    'papers do not answer it), followed by the papers, each with its title, journal, year, PMID and '
                    'the abstract sentences that match the query. Use it for technique and instrument names, '
                    'typical steps and sizes, complications and guidelines. It tells what is usually true, not '
                    'what happens in this video.')

    def __init__(self, snippet_sentences: int = 2, abstract_chars: int = 1500, max_out_len: int = 2500,
                 timeout: int = 20, toolmeta=None):
        BaseTool.__init__(self, toolmeta=toolmeta)
        self._init_pubmed(timeout)
        self.snippet_sentences = snippet_sentences
        self.abstract_chars = abstract_chars
        self.max_out_len = max_out_len

    def apply(
        self,
        query: Annotated[str, Info('A medical-knowledge question, e.g. "What capsulorhexis diameter is recommended '
                                   'in phacoemulsification?", or short key terms')],
        k: Annotated[Optional[int], Info('Number of papers to read (1-10, default 5)')] = 5,
    ) -> Annotated[str, Info('Answer citing PMIDs, then the papers it is based on')]:
        k = max(1, min(int(k or 5), 10))
        is_terms = '?' not in query and (' AND ' in query or len(query.split()) <= 5)
        terms = [query] if is_terms else self._query(query).split(' AND ')
        while True:   # drop the last term until PubMed finds something
            search = ' AND '.join(terms)
            ids, total = self._search(search, k)
            if ids or len(terms) == 1:
                break
            terms = terms[:-1]
        if not ids:
            return f'PubMed query: {search}\nNo good PubMed Search Result was found'
        papers = self._fetch(ids)
        abstracts = '\n\n'.join(f'PMID {p["pmid"]} | {p["title"]} {p["journal"]} ({p["year"]})\n'
                                f'{p["abstract"][:self.abstract_chars] or "(no abstract)"}' for p in papers)
        answer = vlm_chat(
            'Answer the question using only the PubMed abstracts below. Cite every claim with its PMID in '
            'brackets, e.g. [PMID 12345678]. Be brief (at most 4 sentences). If the abstracts do not answer the '
            'question, say "The retrieved papers do not answer this question." and stop. Do not use outside '
            'knowledge.\n\n'
            f'Question: {query if not is_terms else "What do these papers say about " + query + "?"}\n\n'
            f'Abstracts:\n{abstracts}', max_tokens=600)
        words = {w for w in re.findall(r'[a-z0-9]+', (query + ' ' + search).lower()) if len(w) > 2 and w != 'and'}
        listing = ''
        for idx, p in enumerate(papers):
            sents = re.split(r'(?<=[.!?])\s+', p['abstract']) if p['abstract'] else []
            score = lambda n: len(words & set(re.findall(r'[a-z0-9]+', sents[n].lower())))
            best = sorted(sorted(range(len(sents)), key=lambda n: -score(n))[:self.snippet_sentences])
            snippet = ' ... '.join(sents[n] for n in best) or '(no abstract)'
            item = f'{p["title"]} - {p["journal"]} ({p["year"]}), PMID {p["pmid"]}: {snippet}'
            listing += f'{idx + 1} - {item.strip()}\n\n'
        result = (f'Answer: {answer.strip()}\nPubMed query: {search} ({len(papers)} of {total} papers read)\n\n'
                  + listing.rstrip())
        if len(result) > self.max_out_len:
            result = result[:self.max_out_len] + '...'
        return result

    def _query(self, question):
        """Turn the question into a PubMed query with the tool LLM; fall back to the question itself."""
        reply = vlm_chat('Write one PubMed search query that finds papers answering this question. Use 2 to 4 '
                         'medical concepts joined with AND, most important first (e.g. capsulorhexis AND diameter '
                         'AND phacoemulsification). Leave out question words and generic words such as '
                         'recommended, commonly, used, typical. No field tags, no explanation.\nQuestion: '
                         + question, max_tokens=60)
        query = reply.strip().strip('"').splitlines()[0] if reply.strip() else ''
        return query or question
