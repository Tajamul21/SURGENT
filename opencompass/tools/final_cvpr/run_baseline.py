"""No-tool baselines for the end-to-end answer accuracy.

Two baselines, the answer accuracy only, scored with the SAME scorer as the end-to-end runs (GTABenchEvaluator.answer_score:
regex for objective, NLI for open, the grading rule for timeline and comment questions):
  blind  the question only: no video, no tools        (how much the answers can be guessed from the text)
  video  the question + the video as N frames, no tools (what the model sees without being able to search or measure)
The model is asked once, at temperature 0, thinking off, and answers in one or two sentences.

  python tools/final_cvpr/run_baseline.py --mode blind --model qwen3.8-27b --base-url http://localhost:12603/v1 \
         --out outputs/final_run/qwen3.8-27b/baseline_blind.jsonl
  python tools/final_cvpr/run_baseline.py --mode video --model qwen3.8-27b --base-url http://localhost:12603/v1 \
         --out outputs/final_run/qwen3.8-27b/baseline_video.jsonl --frames 32
Gateway models (GPT-6 Astra, Claude, Gemini; /v1/responses, key from $OPENAI_API_KEY, frames sent as low-detail images, spend logged and capped):
  python tools/final_cvpr/run_baseline.py --api responses --mode video --model openai/gpt-6-astra --set subset200 \
         --price-in 10 --price-out 50 --budget 40 --out outputs/final_run/gpt-6-astra/baseline_video.jsonl
Options: --set all|subset200 (default all), --limit N (first N questions), --workers 16, --dry-run (print the first prompt),
--score-only (no model calls: score the answers already in --out), --nli-device cpu|cuda (default: cuda when visible).
Resumable: rerun the same command to fill in missing questions (answered keys are skipped).  Writes <out> (one line per question)
and <out stem>_summary.json.  Frames: _video_frames of opencompass/models/openai_api.py (evenly spaced, max side 768 px, JPEG).
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, '.')
DATA = Path('data/Final_CVPR_clean/all')
THINK = re.compile(r'<think>.*?</think>', re.S)
INSTRUCTION = 'Answer the question in one or two sentences. If you are unsure, give your best guess.'


def first_user(item):
    return next(d['content'] for d in item['dialogs'] if d['role'] == 'user')


def video_path(item):
    for f in item['files']:
        if f.get('type') == 'video' or str(f['path']).endswith('.mp4'):
            return str(DATA / f['path'])
    return None


def build_messages(item, mode, frames, detail=None):
    q = first_user(item)
    if mode == 'blind':
        return [dict(role='user', content=f'{INSTRUCTION}\n\nQuestion: {q}')]
    from opencompass.models.openai_api import _video_frames
    path = video_path(item)
    fr = _video_frames(path, frames)
    head = (f'Video {os.path.basename(path)}: {len(fr)} frames sampled evenly, at '
            + ', '.join(f'{s:.1f}s' for s, _ in fr) + ' (in this order):')
    parts = [dict(type='text', text=head)] + [dict(type='image_url', image_url=dict(url=u, **({'detail': detail} if detail else {}))) for _, u in fr]
    parts.append(dict(type='text', text=f'{INSTRUCTION}\n\nQuestion: {q}'))
    return [dict(role='user', content=parts)]


def ask(base, model, messages, max_tokens, retries=3):
    body = dict(model=model, messages=messages, temperature=0, max_tokens=max_tokens,
                chat_template_kwargs=dict(enable_thinking=False))
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(base.rstrip('/') + '/chat/completions', json.dumps(body).encode(),
                                         {'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=600) as r:
                msg = json.load(r)['choices'][0]['message']
            return THINK.sub('', msg.get('content') or '').strip(), None
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
            last = f'{type(e).__name__}: {e}'
            time.sleep(5 * (i + 1))
    return '', last


def ask_gateway(url, model, key, messages, max_tokens, spend, retries=4):
    """One reply from the gateway's /v1/responses route (requests, like the OpenCompass wrapper: the gateway's front end rejects
    urllib's default client signature with HTTP 403 / error code 1010). The per-minute key limit is waited out (30 s, not a failed try)."""
    import requests
    from opencompass.models.openai_api import _responses_payload, _responses_text
    body = _responses_payload(model, messages, max_tokens, None)
    last, tries = None, 0
    while tries < retries:
        spend.check()
        try:
            r = requests.post(url, json=body, headers={'Authorization': f'Bearer {key}'}, timeout=600)
        except requests.RequestException as e:
            last, tries = f'{type(e).__name__}: {e}', tries + 1
            time.sleep(5 * tries)
            continue
        if r.status_code != 200:
            if 'RPM_LIMITED' in r.text:
                time.sleep(30)
                continue
            last, tries = f'HTTP {r.status_code}: {r.text[:300]}', tries + 1
            time.sleep(5 * tries)
            continue
        try:
            resp = r.json()
        except ValueError:
            last, tries = f'not JSON: {r.text[:200]}', tries + 1
            continue
        spend.add(resp.get('usage'))
        text = _responses_text(resp)
        if text is not None:
            return THINK.sub('', text).strip(), None
        if 'RPM_LIMITED' in str(resp):
            time.sleep(30)
            continue
        last, tries = f'no text in reply: {str(resp)[:200]}', tries + 1
    return '', last


def score(rows, data):
    from opencompass.datasets.gta_bench import GTABenchEvaluator
    ev = GTABenchEvaluator(mode='every', subjective='nli')
    if args.nli_device:
        ev._get_nli().device = args.nli_device
    by = {r['key']: r for r in rows}
    tot = {k: [0, 0.0] for k in ('objective', 'subjective', 'timeline', 'comment')}
    for key, item in data.items():
        r = by.get(key)
        ans = (r or {}).get('answer', '')
        s, kind = ev.answer_score(ans, item['gt_answer'], first_user(item)) if ans else (0.0, ev.answer_kind(item['gt_answer']))
        tot[kind][0] += 1
        tot[kind][1] += s
    n = sum(v[0] for v in tot.values())
    out = dict(answer_acc=100 * sum(v[1] for v in tot.values()) / n, n=n,
               answered=sum(1 for r in rows if r.get('answer')), errors=sum(1 for r in rows if r.get('error')))
    for kind, (c, s) in tot.items():
        out[f'answer_acc_{kind}'] = 100 * s / c if c else None
        out[f'n_{kind}'] = c
    return out


def main():
    global args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', required=True, choices=['blind', 'video'])
    ap.add_argument('--model', required=True)
    ap.add_argument('--base-url', default='http://localhost:12603/v1')
    ap.add_argument('--out', required=True)
    ap.add_argument('--set', default='all', choices=['all', 'subset200'])
    ap.add_argument('--frames', type=int, default=32)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--max-tokens', type=int, help='default 512 (chat) / 4000 (responses: reasoning tokens count)')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--score-only', action='store_true')
    ap.add_argument('--nli-device', default='')
    ap.add_argument('--api', default='chat', choices=['chat', 'responses'],
                    help='chat = an OpenAI-compatible server (vLLM); responses = the API gateway /v1/responses (key: $OPENAI_API_KEY)')
    ap.add_argument('--gateway-url', default=os.environ.get('SURGENT_API_URL', 'https://api.openai.com/v1/responses'))
    ap.add_argument('--price-in', type=float, help='USD per MTok in (gateway runs)')
    ap.add_argument('--price-out', type=float, help='USD per MTok out (gateway runs)')
    ap.add_argument('--budget', type=float, default=40, help='stop when the logged spend reaches this many USD (gateway runs)')
    ap.add_argument('--detail', default='low', help='image detail for gateway runs')
    args = ap.parse_args()

    data = json.loads((DATA / ('dataset_subset200.json' if args.set == 'subset200' else 'dataset.json')).read_text())
    if args.limit:
        data = dict(list(data.items())[:args.limit])
    gw = args.api == 'responses'
    max_tokens = args.max_tokens or (4000 if gw else 512)
    detail = args.detail if gw else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()] if out.exists() else []
    if args.dry_run:
        k, item = next(iter(data.items()))
        m = build_messages(item, args.mode, args.frames, detail)
        c = m[0]['content']
        print('key', k, '| mode', args.mode)
        print(c if isinstance(c, str) else '\n'.join(p['text'] if p['type'] == 'text' else f"<image {len(p['image_url']['url'])} chars>" for p in c[:3] + c[-1:]) + f'\n... ({len(c) - 2} images)')
        return
    if not args.score_only:
        done = {r['key'] for r in rows if r.get('answer')}
        todo = [(k, v) for k, v in data.items() if k not in done]
        rows = [r for r in rows if r['key'] in done]
        print(f'{len(data)} questions, {len(done)} already answered, {len(todo)} to ask ({args.mode}, {args.model})', flush=True)

        spend = key = None
        if gw:
            from opencompass.models.openai_api import SpendLimit
            key = os.environ.get('OPENAI_API_KEY')
            assert key, 'export OPENAI_API_KEY in this terminal first (the gateway key; it is never printed)'
            assert args.price_in is not None and args.price_out is not None, 'gateway runs need --price-in and --price-out'
            spend = SpendLimit(str(out.with_name(out.stem + '_spend.jsonl')), args.budget, args.price_in, args.price_out)
            print(f'gateway run: spend log {out.stem}_spend.jsonl, budget ${args.budget:.0f} (spent so far ${spend.spent():.2f})', flush=True)

        def work(kv):
            k, item = kv
            try:
                msgs = build_messages(item, args.mode, args.frames, detail)
            except Exception as e:     # an unreadable video: recorded, retried on the next run
                return dict(key=k, answer='', error=f'{type(e).__name__}: {e}')
            if gw:
                ans, err = ask_gateway(args.gateway_url, args.model, key, msgs, max_tokens, spend)
            else:
                ans, err = ask(args.base_url, args.model, msgs, max_tokens)
            return dict(key=k, answer=ans, error=err)
        with out.open('w') as fh, ThreadPoolExecutor(args.workers) as ex:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + '\n')
            futs = [ex.submit(work, kv) for kv in todo]
            from tqdm import tqdm
            bar = tqdm(total=len(futs), desc=f'{args.model} {args.mode}', unit='q', smoothing=0.05)
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    r = f.result()
                except BaseException as e:      # BudgetExceeded: stop asking, keep what is answered, score it
                    print(f'STOPPED: {type(e).__name__}: {e}', flush=True)
                    ex.shutdown(wait=False, cancel_futures=True)
                    break
                rows.append(r)
                fh.write(json.dumps(r, ensure_ascii=False) + '\n')
                fh.flush()
                bar.update(1)
                bar.set_postfix(errors=sum(1 for x in rows if x.get('error')))
            bar.close()
    summ = score(rows, data)
    summ.update(mode=args.mode, model=args.model, set=args.set)
    out.with_name(out.stem + '_summary.json').write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in summ.items()}))


if __name__ == '__main__':
    main()
