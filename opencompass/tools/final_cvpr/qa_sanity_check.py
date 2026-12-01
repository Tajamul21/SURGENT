"""Question-answer sanity check of the benchmark (run from opencompass/).

GPT-6 Astra sees ONLY the question and the gold answer of a sample (no video, no set name, no tolerance, no tools). It does not
judge whether the answer is true (it cannot), only whether the question is a sound question and whether the pair makes sense
together. Verdict per sample: "pass", or "review" with a reason.

Usage (the key comes from $OPENAI_API_KEY and is never printed or stored):
  python tools/final_cvpr/qa_sanity_check.py --dry-run                 # show the first prompts, call nothing
  python tools/final_cvpr/qa_sanity_check.py --limit 20 --out outputs/qa_check_test
  python tools/final_cvpr/qa_sanity_check.py --workers 8               # all samples, resumable
Output (default outputs/qa_check/): <key>.json per sample (cached: a re-run only calls the judge for missing samples or
changed prompts), results.jsonl, review.csv (only the review samples, with the reason), summary.md.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

PROMPT_VERSION = 'qa-v2'
DEFAULT_DATA = 'data/Final_CVPR_clean/all/dataset.json'
DEFAULT_URL = os.environ.get('SURGENT_API_URL', 'https://api.openai.com/v1/responses')
DEFAULT_JUDGE = 'openai/gpt-6-astra'

SYSTEM = """\
You review questions for a benchmark of questions about cataract surgery videos. In the benchmark, an answerer watches a \
surgical video and answers the question. You cannot see the video: you only see one question and one reference answer.

Do NOT judge whether the reference answer is TRUE for this particular video. You cannot know that, and it is not your job. \
Judge whether the QUESTION is sound, and whether this question could have this answer AT ALL. The test is: "if the question is \
sound, could this be an answer to it in some real cataract surgery?" If yes, it passes, even if you cannot tell whether it is \
right for the video. If no, it needs review, whatever the video shows.

Give "review" when you find a concrete problem of one of these kinds:
1. WRONG QUESTION: the question is broken, unclear, self-contradictory, cut off, or built on a false premise, whatever the \
answer is.
2. SURGICALLY IMPOSSIBLE PREMISE: the question assumes something that cannot happen in cataract surgery, for example a step \
or instrument that does not belong to it, or steps in an impossible order (lens implantation before the incision, \
phacoemulsification before the capsulorhexis, anything after wound closure that needs the eye open).
3. NOT POSSIBLE TO CHECK: the question cannot be settled by watching a surgical video, because it asks about something that \
cannot be seen (patient history, what happens after the video, pressure, a size in millimetres with no scale in view, internal \
or hidden details, the surgeon's intention or opinion) or it is not about this surgery.
4. THE ANSWER CANNOT ANSWER THIS QUESTION: the answer is the wrong kind of answer (a time for a yes/no question, an instrument \
for a "when" question, a phrase for a "how many" question), is off-topic, empty or nonsense, or does not address what was asked.
5. SURGICALLY IMPOSSIBLE ANSWER: the answer is impossible or absurd as an answer to this question in any cataract surgery, for \
example an instrument that cannot do that action, a step that cannot occur at that point, a structure that is not in the eye, \
a negative or absurd time or duration.
6. CONTRADICTION: the question and the answer contradict each other, or the answer contradicts the question's own premise.
7. NOT A REAL TEST: the question gives the answer away, or only one answer is possible whatever the video shows, or it is so \
vague or broad that nearly any answer would be accepted, or two very different answers would both be reasonable.

Do not flag a pair only because you cannot verify the answer against the video, because the wording is short or informal, or \
because the question is hard. Surgical details that are unusual but possible are not impossible. If the pair is sound, say \
"pass". When several reference answers are given, they are alternative accepted answers: judge whether each one could answer \
the question.

Reply with ONLY one JSON object: {"verdict": "pass" or "review", "reason": "<empty for pass; for review, one to three \
sentences saying exactly what is wrong and naming which of the problem kinds above it is>"}"""


def final_answer(item):
    """The gold written answer: the last assistant message of the gold dialog that has no tool call."""
    for d in reversed(item['dialogs']):
        if d.get('role') == 'assistant' and not d.get('tool_calls') and d.get('content'):
            return str(d['content']).strip()
    return ''


def question_of(item):
    return next(d['content'] for d in item['dialogs'] if d['role'] == 'user').strip()


def answers_of(item):
    """The answer(s) shown to the judge: the gold written answer, plus the other accepted references of open rhexis questions."""
    gt = item['gt_answer']
    text = final_answer(item)
    if isinstance(gt, list):                                    # open rhexis: several accepted reference answers
        refs = [str(r).strip() for r in gt if str(r).strip()]
        return refs or ([text] if text else [])
    if isinstance(gt, dict) and 'whitelist' in gt:             # yes/no style: the expected word(s)
        return [text] if text else [' / '.join(a[0] for a in gt['whitelist'] if a)]
    return [text] if text else [str(gt.get('answer') or gt.get('canonical') or gt.get('comment') or '')]


def build_user(item):
    answers = answers_of(item)
    if len(answers) == 1:
        ans = f'Reference answer:\n{answers[0]}'
    else:
        ans = 'Reference answers (any one of them is accepted):\n' + '\n'.join(f'{i}. {a}' for i, a in enumerate(answers, 1))
    return f'Question:\n{question_of(item)}\n\n{ans}'


class Judge:
    def __init__(self, url, model, effort, max_out, retries=6):
        self.url, self.model, self.effort, self.max_out, self.retries = url, model, effort, max_out, retries
        self.key = os.environ.get('OPENAI_API_KEY')
        if not self.key:
            sys.exit('OPENAI_API_KEY is not set')

    @staticmethod
    def _text(resp):
        if isinstance(resp.get('output_text'), str):
            return resp['output_text']
        texts = [c.get('text', '') for o in resp.get('output') or [] if o.get('type') == 'message'
                 for c in o.get('content', []) if c.get('type') == 'output_text']
        return ''.join(texts) if texts else None

    def __call__(self, system, user):
        data = dict(model=self.model, max_output_tokens=self.max_out,
                    input=[dict(role='system', content=system), dict(role='user', content=user)])
        if self.effort:
            data['reasoning'] = dict(effort=self.effort)
        headers = {'Authorization': f'Bearer {self.key}', 'content-type': 'application/json'}
        last = ''
        for attempt in range(self.retries):
            try:
                r = requests.post(self.url, headers=headers, data=json.dumps(data), timeout=900)
                if r.status_code == 200:
                    text = self._text(r.json())
                    if text:
                        return text
                    last = 'empty reply: ' + str(r.json())[:300]
                else:
                    last = f'HTTP {r.status_code}: {r.text[:300]}'
            except (requests.RequestException, ValueError) as e:
                last = f'{type(e).__name__}: {e}'
            time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(last)


def parse_json(text):
    text = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.M).strip()
    return json.loads(text[text.find('{'):text.rfind('}') + 1])


def validate(parsed):
    if not isinstance(parsed, dict) or parsed.get('verdict') not in ('pass', 'review'):
        raise ValueError('verdict must be "pass" or "review"')
    reason = str(parsed.get('reason') or '').strip()
    if parsed['verdict'] == 'review' and not reason:
        raise ValueError('a review verdict needs a reason')
    return dict(verdict=parsed['verdict'], reason=reason)


def judge_one(judge, key, item, cache_dir):
    user = build_user(item)
    req_hash = hashlib.sha1((PROMPT_VERSION + SYSTEM + user + judge.model).encode()).hexdigest()
    f = cache_dir / f'{key}.json'
    if f.exists():
        c = json.loads(f.read_text())
        if c.get('request_hash') == req_hash and c.get('verdict') in ('pass', 'review'):
            return c
    rec = dict(key=key, question=question_of(item), answers=answers_of(item), prompt_version=PROMPT_VERSION,
               request_hash=req_hash, judge=judge.model, verdict=None, reason=None, error=None)
    for _ in range(3):      # an unusable reply is asked again
        try:
            raw = judge(SYSTEM, user)
            rec.update(validate(parse_json(raw)), error=None)
            break
        except Exception as e:  # noqa: BLE001
            rec['error'] = f'{type(e).__name__}: {e}'
    cache_dir.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=DEFAULT_DATA)
    ap.add_argument('--out', default='outputs/qa_check')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--keys', help='comma-separated sample keys')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--url', default=DEFAULT_URL)
    ap.add_argument('--judge-model', default=DEFAULT_JUDGE)
    ap.add_argument('--effort', default='medium', help='reasoning effort of the judge ("" to omit)')
    ap.add_argument('--max-out', type=int, default=8000)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    data = json.loads(Path(args.data).read_text())
    keys = args.keys.split(',') if args.keys else list(data)
    keys = keys[:args.limit] if args.limit else keys
    out = Path(args.out)

    if args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'dry_run_system.txt').write_text(SYSTEM)
        sample = keys[:1] + [k for k in keys if data[k].get('set') == 'phase_timeline'][:1] + \
            [k for k in keys if isinstance(data[k]['gt_answer'], list)][:1]
        for k in dict.fromkeys(sample):
            (out / f'dry_run_user_{k}.txt').write_text(build_user(data[k]))
            print(f'--- sample {k} ---\n{build_user(data[k])}\n')
        print(f'{len(keys)} samples would be sent; system prompt written to {out}/dry_run_system.txt')
        return

    judge = Judge(args.url, args.judge_model, args.effort or None, args.max_out)
    cache = out / 'cache'
    results, lock, done = {}, threading.Lock(), [0]
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(judge_one, judge, k, data[k], cache): k for k in keys}
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                results[futs[fut]] = rec
                done[0] += 1
                if rec.get('error'):
                    print(f'  FAILED {futs[fut]}: {rec["error"][:200]}', file=sys.stderr)
                if done[0] % 50 == 0 or done[0] == len(keys):
                    print(f'  {done[0]}/{len(keys)}', file=sys.stderr)

    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in keys:
        r = results[k]
        rows.append(dict(key=k, set=data[k].get('set', ''), verdict=r.get('verdict') or 'FAILED', reason=r.get('reason') or r.get('error') or '',
                         question=r['question'], answers=' || '.join(r['answers'])))
    (out / 'results.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows))
    review = [x for x in rows if x['verdict'] != 'pass']
    with open(out / 'review.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['key', 'set', 'verdict', 'reason', 'question', 'answers'])
        w.writeheader()
        w.writerows(review)
    by_set = {}
    for x in rows:
        c = by_set.setdefault(x['set'], dict(total=0, review=0, failed=0))
        c['total'] += 1
        c['review'] += x['verdict'] == 'review'
        c['failed'] += x['verdict'] == 'FAILED'
    lines = [f'QA sanity check ({PROMPT_VERSION}, judge {args.judge_model}), {len(rows)} samples: '
             f'{sum(x["verdict"] == "pass" for x in rows)} pass, {sum(x["verdict"] == "review" for x in rows)} review, '
             f'{sum(x["verdict"] == "FAILED" for x in rows)} failed (re-run the same command to retry only those).', '',
             '| set | samples | review | failed |', '|---|---|---|---|']
    lines += [f'| {s} | {c["total"]} | {c["review"]} | {c["failed"]} |' for s, c in by_set.items()]
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'review list: {out}/review.csv')


if __name__ == '__main__':
    main()
