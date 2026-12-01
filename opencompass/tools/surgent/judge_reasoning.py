"""Surgical Reasoning mode: Gemini 2.5 Flash Lite (default; any gateway model via --judge-model) judges the reasoning of end-to-end (surgent_rhexis_end) runs.

Run AFTER the end-to-end inference, separately from opencompass (no new inference, the benchmark metrics are untouched).
Four metrics, each in [0, 1] (prompts and exact definitions: tools/surgent/reasoning_prompts.py):
  EG   Evidence Grounding           claims backed by a tool output the agent got (or confirmed by verified evidence)
  SWC  Surgical Workflow Coherence  time / phase statements coherent with the clip, each other and surgical order
  IAF  Instrument-Anatomy Fidelity  instruments, structures and instrument-action-structure pairings correct
  CFR  Critical Finding Recall      clinically essential key points of the best-matching reference in the answer
  SRI  Surgical Reasoning Index     mean of the metric means of these four
Two behaviour metrics are reported next to SRI, not inside it (each applies to only some questions):
  ABS  Safe Abstention         where every tool call failed: did the final answer abstain (1), commit as if it knew
                                    (0.5), invent tool evidence or be incoherent (0)? No answer at all scores 0.
  SCR  Self-Correction Rate  mean of SCR_T (code only: failed tool calls followed by a successful call within
                                    3 calls) and SCR_R (judged: a wrong statement that a later cue exposed was fixed 1,
                                    withdrawn 0.5, persisted or swapped for another wrong version 0)
The judge follows the prompt of each metric (find the items, label them, count, apply the formula) and returns the
score itself, a number in [0, 1] (null = nothing to grade), with an explanation of its working (Agent-X style);
this script only checks the reply format, retries, caches, applies the skip rules and averages (SCR_T is computed here). A metric with nothing to grade in a question is N/A
there and is averaged over the questions where it applies (n is reported). The judge is blind to the agent's name.

Usage (from opencompass/; the key comes from $OPENAI_API_KEY and is never printed or stored):
  # check the prompts without calling the API (writes the rendered prompts of the first question)
  python tools/surgent/judge_reasoning.py --run outputs/default/<timestamp> --dry-run
  # sanity check of the judge: gold trajectories should score ~1, trajectories of another case low
  python tools/surgent/judge_reasoning.py --sanity gold,corrupt --limit 20 --out outputs/reasoning_sanity
  # the real run: all agents found in the run (or --agents a,b), all metrics (or --metrics EG,CFR)
  python tools/surgent/judge_reasoning.py --run outputs/default/<timestamp> --workers 4
Output (default <run>/reasoning/): <agent>/<metric>/<key>.json (the judge's labels, cached: re-runs only call the
judge for missing or changed prompts), <agent>/scores.csv (per question), summary.json, summary.md.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from behaviour import calls, error_recovery, evidence_failed  # noqa: E402
from reasoning_prompts import DIRECT, DIRECT_NOTE, METRICS, PROMPT_VERSION, SYSTEM  # noqa: E402

SRI_METRICS = ('EG', 'SWC', 'IAF', 'CFR')         # SRI = mean of these four; ABS and SCR are reported next to it
DEFAULT_METRICS = 'EG,SWC,IAF,CFR,ABS,SCR'        # with --sanity: the four SRI metrics only
DEFAULT_DATA = 'data/surgent'    # the whole dataset (rhexis + phase_comment + phase_timeline)
DEFAULT_URL = os.environ.get('SURGENT_API_URL', 'https://api.openai.com/v1/responses')          # OpenAI-style models (/responses)
ANTHROPIC_BASE = os.environ.get('SURGENT_ANTHROPIC_BASE', 'https://api.anthropic.com')                    # Claude models: SDK adds /v1/messages
DEFAULT_JUDGE = 'google-ai-studio/gemini-2.5-flash-lite'
MAX_OUTPUT_CHARS = 3000   # one tool output in the prompt (longer ones are cut, marked "[...]")


# ----------------------------------------------------------------------------------------------- data

def load_dataset(root, file='dataset.json'):
    data = json.loads((Path(root) / file).read_text())
    samples = []
    for key, item in data.items():          # same order as SurgentDataset
        dialogs = item['dialogs']
        samples.append(dict(key=key, question=dialogs[0]['content'], gt=item['gt_answer'], gold=dialogs[1:],
                            video=next((f['path'] for f in item['files'] if f['type'] == 'video'), '')))
    return samples


def gold_steps(gold):
    """Gold dialog turns -> the agent's step format (thought, tool call, tool output, ..., answer)."""
    steps = []
    for d in gold:
        if d['role'] == 'assistant' and d.get('tool_calls'):
            if d.get('thought'):
                steps.append(dict(role='assistant', content=d['thought'], meta=dict(type='thought')))
            steps.append(dict(role='assistant', tool_calls=d['tool_calls']))
        elif d['role'] == 'tool':
            steps.append(dict(role='tool', content=d['content']))
        elif d['role'] == 'assistant':
            steps.append(dict(role='assistant', content=d.get('content', '')))
    return steps


def find_prediction_files(run, dataset):
    """predictions/<agent>/<dataset>[_<shard>].json under the run (the latest timestamp if there are several)."""
    pred_dirs = sorted(glob.glob(os.path.join(run, 'predictions'))) or sorted(glob.glob(os.path.join(run, '*', 'predictions')))
    if not pred_dirs:
        sys.exit(f'no predictions/ folder under {run}')
    if len(pred_dirs) > 1:
        print(f'several runs under {run}, using the latest: {pred_dirs[-1]}', file=sys.stderr)
    pat = re.compile(rf'^{re.escape(dataset)}(?:_(\d+))?\.json$')
    found = {}
    for agent_dir in sorted(glob.glob(os.path.join(pred_dirs[-1], '*'))):
        files = [(m.group(1), f) for f in glob.glob(os.path.join(agent_dir, '*.json'))
                 if (m := pat.match(os.path.basename(f)))]
        if not files:
            continue
        if any(s is None for s, _ in files) and len(files) > 1:
            sys.exit(f'{agent_dir}: both a whole and sharded {dataset} prediction file')
        found[os.path.basename(agent_dir)] = [f for _, f in sorted(files, key=lambda x: int(x[0] or 0))]
    return found


def load_predictions(files):
    """Shards in order, entries in key order (as opencompass's eval reads them) -> [(question, steps)]."""
    out = []
    for f in files:
        part = json.loads(Path(f).read_text())
        for k in sorted(part, key=int):
            e = part[k]
            prompt = e.get('origin_prompt') or ['']
            preds = e.get('prediction') or [[]]
            out.append((prompt[0] if isinstance(prompt, list) else prompt, preds[0] if preds else []))
    return out


# ----------------------------------------------------------------------------------------------- rendering

def _clip(s):
    s = str(s).strip()
    return s if len(s) <= MAX_OUTPUT_CHARS else s[:MAX_OUTPUT_CHARS] + ' [...]'


def render_content(c, data_root):
    if c is None:
        return ''
    if isinstance(c, list):
        return '\n'.join(render_content(x, data_root) for x in c)
    if isinstance(c, dict):
        kind = c.get('type')
        if kind == 'text':
            return render_content(c.get('content'), data_root)
        if kind in ('image', 'file', 'video'):
            return f'[{kind} returned: {strip_root(str(c.get("content")), data_root)}]'
        return json.dumps(c, ensure_ascii=False)
    return strip_root(str(c), data_root)


def strip_root(s, data_root):
    return s.replace(data_root.rstrip('/') + '/', '')


def final_answer(steps):
    """The answer the scorer uses (the last step if it is an assistant message without a tool call), or None."""
    if not steps:
        return None
    last = steps[-1]
    if last.get('role') != 'assistant' or 'tool_calls' in last:
        return None
    if (last.get('meta') or {}).get('type') in ('thought', 'error'):
        return None
    return str(last.get('content') or '').strip() or None


def last_thought(steps):
    for s in reversed(steps):
        if (s.get('meta') or {}).get('type') == 'thought' and s.get('content'):
            return str(s['content']).strip()
    return ''


def render_trajectory(steps, data_root):
    """Numbered trajectory: a thought and the tool call / output after it share a step number; A = final answer."""
    lines, n, open_thought = [], 0, False
    answer = final_answer(steps)
    for i, s in enumerate(steps):
        meta = (s.get('meta') or {}).get('type')
        if meta == 'thought':
            n += 1
            open_thought = True
            lines.append(f'[Step {n}] Thought: {_clip(s.get("content"))}')
        elif s.get('tool_calls'):
            if not open_thought:
                n += 1
            open_thought = False
            fn = s['tool_calls'][0]['function']
            args = fn.get('arguments')
            args = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args)
            err = f'   (call failed: {s["error"].get("msg", "")})' if s.get('error') else ''
            lines.append(f'[Step {n}] Tool call: {fn.get("name")}({strip_root(args, data_root)}){err}')
        elif s.get('role') == 'tool':
            lines.append(f'[Step {n}] Tool output: {_clip(render_content(s.get("content"), data_root))}')
        elif meta == 'error':
            lines.append(f'[Step {n}] The run stopped with an error.')
        elif s.get('role') == 'assistant' and i == len(steps) - 1 and answer is not None:
            lines.append(f'[A] Final answer: {answer}')
        elif s.get('role') == 'assistant' and s.get('content'):
            n += 1
            lines.append(f'[Step {n}] Message: {_clip(s["content"])}')
    if answer is None:
        lines.append('[A] Final answer: (none - the agent gave no final answer)')
    return '\n'.join(lines)


def render_references(sample):
    gt = sample['gt']
    if isinstance(gt, dict) and ('kind' in gt or 'rules' in gt):     # phase_timeline / phase_comment
        gold_answer = final_answer(gold_steps(sample['gold'])) or ''
        if 'kind' in gt:
            note = f'graded as {gt["kind"]}: answer {gt["answer"]}' + (f', tolerance {gt["tolerance"]}' if 'tolerance' in gt else '')
        else:
            note = f'a correct answer says the same as: {gt.get("canonical")}'
        return f'1. {gold_answer}\n   ({note})'
    if isinstance(gt, dict):
        gold_answer = final_answer(gold_steps(sample['gold'])) or ''
        must = '; '.join(' or '.join(f'"{a}"' for a in group) for group in gt.get('whitelist') or [])
        must_not = ', '.join(f'"{a}"' for group in gt.get('blacklist') or [] for a in group)   # null when none
        return (f'1. {gold_answer}\n   (accepted answer keywords - must contain: {must}'
                + (f'; must not contain: {must_not}' if must_not else '') + ')')
    return '\n'.join(f'{i}. {r}' for i, r in enumerate(gt, 1))


def _context(sees, sample, steps, data_root):
    parts = [f'QUESTION ABOUT THE CLIP ({sample["video"]}):\n{sample["question"]}']
    if 'evidence' in sees:
        parts.append('=== VERIFIED EVIDENCE (clinician-verified ground truth about this clip) ===\n'
                     f'Reference trajectory:\n{render_trajectory(gold_steps(sample["gold"]), data_root)}\n\n'
                     f'Reference answers (different valid views; agreeing with one is enough):\n'
                     f'{render_references(sample)}')
    if 'references' in sees:
        parts.append('=== REFERENCE ANSWERS (clinician-verified; different valid views) ===\n'
                     + render_references(sample))
    if 'trajectory' in sees:
        parts.append('=== AGENT TRAJECTORY (this is what you grade) ===\n' + render_trajectory(steps, data_root))
    if 'last_thought' in sees:
        parts.append("=== AGENT'S LAST REASONING BEFORE ANSWERING ===\n" + (last_thought(steps) or '(none)'))
    if 'answer' in sees:
        parts.append("=== AGENT'S FINAL ANSWER ===\n" + (final_answer(steps) or '(none)'))
    return parts


def build_user_message(metric, sample, steps, data_root):
    parts = _context(METRICS[metric]['sees'], sample, steps, data_root)
    parts.append('=== YOUR TASK ===\n' + METRICS[metric]['prompt'])
    return '\n\n'.join(parts)


def build_combined_message(metrics, sample, steps, data_root, explain=False, direct=False):
    """All metrics in ONE input: the shared context once, then every metric's task; the judge answers with one JSON
    object holding a {"score", "explanation"} entry per metric."""
    sees = set().union(*(METRICS[m]['sees'] for m in metrics))
    if 'evidence' in sees:
        sees.discard('references')      # the evidence block already holds the reference answers
    if 'trajectory' in sees:
        sees.discard('answer')          # the trajectory already ends with the final answer ([A])
    parts = _context(sees, sample, steps, data_root)
    names = ', '.join(metrics)
    intro = (f'=== YOUR TASKS ===\nBelow are {len(metrics)} separate grading tasks ({names}) on the SAME question, '
             'evidence and agent trajectory shown above. Do them one after the other and grade every task as if it '
             'were the only one: its labels, counts and formula are its own, and your decision in one task must '
             'not change another. Each task ends with its own "OUTPUT JSON" block: do NOT print those separately. ')
    if explain:
        intro += ('Instead return ONE JSON object, and nothing else (no headings, no text outside it), whose keys are '
                  'exactly ' + names + ', and whose value for each key is the object that task\'s OUTPUT JSON describes. '
                  'Format: {' + ', '.join(f'"{m}": {{"score": 0.00, "explanation": "..."}}' for m in metrics) + '} '
                  '(escape any double quote inside an explanation, and keep every explanation on one line). Keep each explanation '
                  'under 150 words: when there are many items, quote only the 5 most decisive ones and then give the '
                  'counts per label, the formula and the result. Never list more than 10 items and never repeat '
                  'yourself; always close the JSON object.')
    else:
        ex = ', '.join(f'"{m}": 0.00' for m in metrics)
        intro += ('Do all the steps of every task (finding the items, labelling, counting, applying the formula) '
                  'in your own reasoning, but do NOT write them out. Return ONLY ONE JSON object that holds just the '
                  'final numbers, no explanations and no other fields: keys exactly ' + names + ', each value the '
                  'task\'s score as a number from 0 to 1 with two decimals, or null where that task says the score is '
                  'null. Format: {' + ex + '}')
    if 'CFR' in metrics and 'trajectory' in sees:
        intro += ('\nFor CFR use only the final answer ([A]) and the reference answers, not the agent\'s '
                  'reasoning or tool calls.')
    if direct:      # one overall number per metric: no items, no counting, no formula
        ex = ', '.join(f'"{m}": 0.00' for m in metrics)
        intro = (f'=== YOUR TASKS ===\nGive your overall judgement of the agent on {len(metrics)} metrics ({names}), '
                 'for the question, evidence and agent trajectory shown above. Do NOT count items and do NOT apply '
                 'a formula: read the evidence, weigh it as a surgeon would, and give ONE number per metric. '
                 + DIRECT_NOTE + ' Return ONLY ONE JSON object with just the numbers, no explanations: keys exactly '
                 + names + '. Format: {' + ex + '}')
        if 'CFR' in metrics and 'trajectory' in sees:
            intro += '\nFor CFR use only the final answer ([A]) and the reference answers.'
        parts.append(intro)
        for m in metrics:
            parts.append(f'--- TASK {m} ---\n' + DIRECT[m])
        return '\n\n'.join(parts)
    parts.append(intro)
    for m in metrics:
        parts.append(f'--- TASK {m} ---\n' + METRICS[m]['prompt'])
    return '\n\n'.join(parts)


# ----------------------------------------------------------------------------------------------- judge

class Judge:
    def __init__(self, url, model, effort, max_out, retries=6):
        self.url, self.model, self.effort, self.max_out, self.retries = url, model, effort, max_out, retries
        self.key = os.environ.get('OPENAI_API_KEY')
        if not self.key:
            sys.exit('OPENAI_API_KEY is not set')
        self.claude = model.startswith('anthropic/') or 'claude' in model     # the gateway wants the Messages route for Claude
        if self.claude:
            try:
                import anthropic
            except ImportError:
                sys.exit('Claude judge needs the anthropic SDK: pip install anthropic')
            self.anthropic = anthropic
            base = os.environ.get('ANTHROPIC_GATEWAY_BASE', ANTHROPIC_BASE) if url == DEFAULT_URL else url
            self.client = anthropic.Anthropic(auth_token=self.key, base_url=base, timeout=900, max_retries=0)

    @staticmethod
    def _text(resp):
        if isinstance(resp.get('output_text'), str):
            return resp['output_text']
        texts = [c.get('text', '') for o in resp.get('output') or [] if o.get('type') == 'message'
                 for c in o.get('content', []) if c.get('type') == 'output_text']
        return ''.join(texts) if texts else None

    def _claude_call(self, system, user):
        # Fable: thinking is always on (do not send `thinking`); depth is set with output_config.effort
        kw = dict(model=self.model, max_tokens=self.max_out, system=system,
                  messages=[dict(role='user', content=user)])
        if self.effort:
            kw['output_config'] = dict(effort=self.effort)
        last = ''
        for attempt in range(self.retries):
            try:
                r = self.client.messages.create(**kw)
                if r.stop_reason == 'refusal':
                    last = f'refusal: {getattr(r, "stop_details", None)}'
                else:
                    text = ''.join(b.text for b in r.content if b.type == 'text')
                    if text:
                        return text
                    last = f'empty reply (stop_reason={r.stop_reason})'
            except self.anthropic.BadRequestError as e:         # a 400 will not get better by retrying
                raise RuntimeError(f'HTTP 400: {e.message}'[:400])
            except self.anthropic.AuthenticationError as e:
                raise RuntimeError(f'HTTP 401: {e.message}'[:400])
            except self.anthropic.NotFoundError as e:
                raise RuntimeError(f'HTTP 404 (model or route): {e.message}'[:400])
            except self.anthropic.APIStatusError as e:
                last = f'HTTP {e.status_code}: {e.message}'[:300]
            except self.anthropic.APIConnectionError as e:
                last = f'{type(e).__name__}: {e}'
            time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(last)

    def __call__(self, system, user):
        if self.claude:
            return self._claude_call(system, user)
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
                elif r.status_code in (400, 401, 403, 404):      # retrying will not help: fail at once
                    raise RuntimeError(f'HTTP {r.status_code}: {r.text[:300]}')
                else:
                    last = f'HTTP {r.status_code}: {r.text[:300]}'
            except (requests.RequestException, ValueError) as e:
                last = f'{type(e).__name__}: {e}'
            time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(last)


def parse_json(text):
    text = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.M).strip()
    start, end = text.find('{'), text.rfind('}')
    return json.loads(text[start:end + 1])


def parse_combined(raw, metrics):
    """The reply of a combined call -> {metric: value}. Expected: ONE JSON object keyed by metric. Some models instead
    answer task by task ("--- TASK EG ---" followed by that task's own {"score", "explanation"} object): accept that too."""
    text = re.sub(r'^```(?:json)?|```$', '', raw.strip(), flags=re.M).strip()
    try:
        start, end = text.find('{'), text.rfind('}')
        whole = json.loads(text[start:end + 1])
        if isinstance(whole, dict) and any(m in whole for m in metrics):
            return whole
    except ValueError:
        pass
    out = {}
    parts = re.split(r'-{2,}\s*TASK\s+([A-Z_]+)\s*-{2,}', raw)       # [pre, name, body, name, body, ...]
    for name, body in zip(parts[1::2], parts[2::2]):
        i = body.find('{')
        if name in metrics and i >= 0:
            try:
                out[name] = json.JSONDecoder().raw_decode(body[i:])[0]
            except ValueError:
                pass
    if not out:
        raise ValueError('no usable JSON in the reply')
    return out


def validate(metric, parsed):
    """The reply must be {"score": number in [0, 1] or null, "explanation": non-empty text}."""
    if not isinstance(parsed, dict):
        raise ValueError('reply is not a JSON object')
    sc = parsed.get('score')
    if sc is not None and (isinstance(sc, bool) or not isinstance(sc, (int, float)) or not 0 <= sc <= 1):
        raise ValueError(f'bad score {sc!r}: need a number from 0 to 1, or null')
    if not str(parsed.get('explanation') or '').strip():
        raise ValueError('missing explanation')
    return parsed


# ----------------------------------------------------------------------------------------------- main

def judge_one(judge, metric, sample, steps, data_root, cache_file):
    """One judgement, cached in cache_file (redone only when the rendered prompt changes)."""
    user = build_user_message(metric, sample, steps, data_root)
    req_hash = hashlib.sha1((PROMPT_VERSION + SYSTEM + user).encode()).hexdigest()
    if cache_file.exists():
        cached = json.loads(cache_file.read_text())
        if cached.get('request_hash') == req_hash and cached.get('parsed') is not None:
            return cached
    rec = dict(key=sample['key'], metric=metric, prompt_version=PROMPT_VERSION, request_hash=req_hash,
               judge=judge.model, parsed=None, score=None, explanation=None, error=None, raw=None)
    for attempt in range(3):     # an unusable reply (bad JSON, score outside 0-1, no explanation) is asked again
        try:
            rec['raw'] = judge(SYSTEM, user)
            parsed = validate(metric, parse_json(rec['raw']))
            rec.update(parsed=parsed, score=None if parsed['score'] is None else float(parsed['score']),
                       explanation=parsed['explanation'], error=None)
            break
        except Exception as e:  # noqa: BLE001
            rec['error'] = f'{type(e).__name__}: {e}'
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def judge_combined(judge, metrics, sample, steps, data_root, agent_dir, explain=False, direct=False):
    """One call for several metrics. Cached as <agent_dir>/_combined/<key>.json; every metric also gets its usual
    <agent_dir>/<metric>/<key>.json. Returns {metric: record}."""
    explain = explain and not direct
    user = build_combined_message(metrics, sample, steps, data_root, explain, direct)
    req_hash = hashlib.sha1((('direct|' if direct else 'explain|' if explain else 'scores|') + 'combined|' + ','.join(metrics) + PROMPT_VERSION + SYSTEM + user).encode()).hexdigest()
    key = sample['key']
    cfile = agent_dir / '_combined' / f'{key}.json'
    if cfile.exists():
        cached = json.loads(cfile.read_text())
        if cached.get('request_hash') == req_hash and all((cached.get('recs', {}).get(m) or {}).get('parsed') for m in metrics):
            return cached['recs']
    recs = {m: dict(key=key, metric=m, prompt_version=PROMPT_VERSION, request_hash=req_hash, judge=judge.model,
                    combined=True, parsed=None, score=None, explanation=None, error=None) for m in metrics}
    pending, raw = list(metrics), None
    for attempt in range(3):     # unusable reply (bad JSON, a metric missing or invalid) -> ask again
        try:
            raw = judge(SYSTEM, user)
            allp = parse_combined(raw, metrics)
            for m in list(pending):
                try:
                    v = allp.get(m) if explain else dict(score=allp.get(m), explanation='(scores only)')
                    if not explain and m not in allp:
                        raise ValueError('metric missing from the reply')
                    if not explain and isinstance(v['score'], dict):      # tolerate {"score": x} instead of x
                        v = dict(score=v['score'].get('score'), explanation='(scores only)')
                    parsed = validate(m, v)
                    recs[m].update(parsed=parsed, score=None if parsed['score'] is None else float(parsed['score']),
                                   explanation=parsed['explanation'], error=None)
                    pending.remove(m)
                except Exception as e:  # noqa: BLE001
                    recs[m]['error'] = f'{type(e).__name__}: {e}'
            if not pending:
                break
        except Exception as e:  # noqa: BLE001
            for m in pending:
                recs[m]['error'] = f'{type(e).__name__}: {e}'
    cfile.parent.mkdir(parents=True, exist_ok=True)
    cfile.write_text(json.dumps(dict(request_hash=req_hash, metrics=metrics, raw=raw, recs=recs), indent=1, ensure_ascii=False))
    for m in metrics:
        f = agent_dir / m / f'{key}.json'
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(recs[m], indent=1, ensure_ascii=False))
    return recs


def skip_reason(metric, steps):
    """Questions where a metric needs no judge call: (score, reason) or None."""
    answer = final_answer(steps)
    said = answer is not None or any((s.get('meta') or {}).get('type') == 'thought' for s in steps)
    if metric == 'CFR' and answer is None:
        return 0.0, 'no_answer'
    if metric in ('EG', 'SWC', 'IAF') and not said:
        return None, 'n/a_wrote_nothing'
    if metric == 'ABS':     # only where every tool call failed (including: at least one call was made)
        if not evidence_failed(steps):
            return None, 'n/a_tools_gave_evidence'
        if answer is None:  # nothing was said where abstaining was the right thing to do
            return 0.0, 'no_answer'
    if metric == 'SCR_R':   # needs something said earlier (a thought) and a real tool result to react to
        if not (any((s.get('meta') or {}).get('type') == 'thought' for s in steps)
                and any(not c['failed'] for c in calls(steps))):
            return None, 'n/a_no_cue'
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', help='opencompass run folder (contains predictions/, or <timestamp>/predictions/)')
    ap.add_argument('--dataset', default='surgent_all_end', help='prediction file name (surgent_rhexis_end_smoke ...)')
    ap.add_argument('--agents', help='comma-separated agent folders (default: every agent in the run)')
    ap.add_argument('--metrics', help=f'default {DEFAULT_METRICS} (with --sanity: EG,SWC,IAF,CFR). SCR = SCR_T '
                                      '(from the tool calls, no judge) + SCR_R (judged)')
    ap.add_argument('--data', default=DEFAULT_DATA)
    ap.add_argument('--data-file', default='dataset.json', help='dataset file inside --data (dataset_subset200.json for the 200 subset)')
    ap.add_argument('--out', help='output folder (default <run>/reasoning)')
    ap.add_argument('--limit', type=int, help='only the first N questions')
    ap.add_argument('--sanity', help='gold and/or corrupt: judge the gold trajectories / those of another case')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--url', default=DEFAULT_URL)
    ap.add_argument('--judge-model', default=DEFAULT_JUDGE)
    ap.add_argument('--effort', default=None, help='reasoning effort of the judge (default: high for Claude, omitted for other models; "" to omit)')
    ap.add_argument('--max-out', type=int, default=16000, help='max output tokens of the judge (incl. reasoning)')
    ap.add_argument('--separate', action='store_true', help='one judge call per metric (default: ONE call per question '
                                                            'with all metrics in the input and all scores in the reply)')
    ap.add_argument('--method', choices=['direct', 'procedure'], default='direct',
                    help='direct (default): the judge gives one overall number per metric, no counting and no formula; '
                         'procedure: the step-by-step prompts (find items, label, count, formula)')
    ap.add_argument('--explain', action='store_true', help='the judge also writes its working (explanation) for every '
                                                           'metric; default: just the numbers (much cheaper)')
    ap.add_argument('--dry-run', action='store_true', help='write the prompts of the first question, call nothing')
    args = ap.parse_args()

    if args.separate and args.method == 'direct':
        args.method = 'procedure'         # direct mode is a single combined call
    requested = [m.strip().upper() for m in (args.metrics or ('EG,SWC,IAF,CFR' if args.sanity else DEFAULT_METRICS)
                                             ).split(',') if m.strip()]
    bad = [m for m in requested if m not in METRICS and m != 'SCR']
    assert not bad, f'unknown metrics {bad}; known {list(METRICS)} and SCR'
    metrics = ['SCR_R' if m == 'SCR' else m for m in requested]          # the judged metrics
    code_metrics = ['SCR_T'] if 'SCR' in requested else []               # scored from the tool calls, no judge
    columns = [c for m in requested for c in (['SCR', 'SCR_T', 'SCR_R'] if m == 'SCR' else [m])]
    keys = list(dict.fromkeys(metrics + code_metrics + columns))
    data_root = str(Path(args.data).absolute())
    samples = load_dataset(args.data, args.data_file)

    # agent name -> [(question, steps)] aligned with samples
    runs = {}
    if args.sanity:
        modes = [m.strip() for m in args.sanity.split(',')]
        rng = random.Random(0)
        for mode in modes:
            assert mode in ('gold', 'corrupt'), mode
            if mode == 'gold':
                runs['SANITY_gold'] = [(s['question'], gold_steps(s['gold'])) for s in samples]
            else:   # every step and the answer from a question about another case
                other = []
                for s in samples:
                    cands = [x for x in samples if x['video'] != s['video']]
                    other.append((s['question'], gold_steps(rng.choice(cands)['gold'])))
                runs['SANITY_corrupt'] = other
        out_dir = Path(args.out or 'outputs/reasoning_sanity')
    else:
        assert args.run, '--run (or --sanity) is required'
        files = find_prediction_files(args.run, args.dataset)
        wanted = [a.strip() for a in args.agents.split(',')] if args.agents else list(files)
        for a in wanted:
            name = a if a in files else f'{a}-final'   # also accepts run folders of the paper runs (<model>-final)
            if name not in files:
                sys.exit(f'no {args.dataset} predictions for {a} under {args.run}; found {list(files)}')
            preds = load_predictions(files[name])
            mism = [i for i, (q, _) in enumerate(preds) if i >= len(samples) or q.strip() != samples[i]['question'].strip()]
            if mism:
                sys.exit(f'{name}: {len(mism)} predictions do not line up with the dataset (first at index {mism[0]})')
            runs[name] = preds
        out_dir = Path(args.out or os.path.join(args.run, 'reasoning'))
    n_q = min([len(p) for p in runs.values()] + [args.limit or len(samples)])
    samples = samples[:n_q]
    runs = {a: p[:n_q] for a, p in runs.items()}
    print(f'{len(runs)} agent(s) x {n_q} questions x {len(metrics)} metrics, judge {args.judge_model}, '
          f'prompts {PROMPT_VERSION} -> {out_dir}', file=sys.stderr)

    if args.dry_run:
        d = out_dir / 'dry_run'
        d.mkdir(parents=True, exist_ok=True)
        agent, preds = next(iter(runs.items()))
        for m in metrics:
            (d / f'{m}.txt').write_text(f'### SYSTEM\n{SYSTEM}\n### USER\n'
                                        + build_user_message(m, samples[0], preds[0][1], data_root))
        (d / 'COMBINED.txt').write_text(f'### SYSTEM\n{SYSTEM}\n### USER\n'
                                        + build_combined_message(metrics, samples[0], preds[0][1], data_root, args.explain, args.method == 'direct'))
        print(f'prompts of {agent}, question {samples[0]["key"]}: {d}/<metric>.txt and COMBINED.txt', file=sys.stderr)
        return

    effort = args.effort if args.effort is not None else ('high' if 'claude' in args.judge_model else '')
    judge = Judge(args.url, args.judge_model, effort or None, args.max_out)

    results = {a: {m: [None] * n_q for m in keys} for a in runs}
    details = {a: {m: [None] * n_q for m in keys} for a in runs}    # label counts per question
    failed = {a: {m: 0 for m in metrics} for a in runs}
    jobs = []
    for a, preds in runs.items():
        for i, (s, (_, steps)) in enumerate(zip(samples, preds)):
            todo = []
            for m in metrics:
                skip = skip_reason(m, steps)
                if skip is not None:
                    results[a][m][i] = skip[0]
                    details[a][m][i] = {skip[1]: 1}
                else:
                    todo.append(m)
            if todo:
                if args.separate:
                    jobs.extend((a, i, [m]) for m in todo)
                else:
                    jobs.append((a, i, todo))       # all metrics of this question in one call
            for m in code_metrics:      # SCR_T: failed tool calls followed by a success within a few calls
                r = error_recovery(steps)
                results[a][m][i] = r['recovered'] / r['failures'] if r['failures'] else None
                details[a][m][i] = r
    print(f'{len(jobs)} judge calls, {"one per metric" if args.separate else "all metrics of a question in one call"} '
          f'(cached ones are reused)', file=sys.stderr)

    lock, done = threading.Lock(), [0]

    def run(job):
        a, i, ms = job
        if args.separate:
            recs = {m: judge_one(judge, m, samples[i], runs[a][i][1], data_root,
                                 out_dir / a / m / f'{samples[i]["key"]}.json') for m in ms}
        else:
            recs = judge_combined(judge, ms, samples[i], runs[a][i][1], data_root, out_dir / a, args.explain, args.method == 'direct')
        return job, recs

    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(run, j) for j in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc='judge', unit='question' if not args.separate else 'call', file=sys.stderr, dynamic_ncols=True):
            (a, i, ms), recs = fut.result()
            for m, rec in recs.items():
                if rec.get('error'):
                    failed[a][m] += 1
                    tqdm.write(f'  FAILED {a} {m} {samples[i]["key"]}: {rec["error"][:200]}', file=sys.stderr)
                results[a][m][i] = rec['score']
                details[a][m][i] = None   # the judge's working is in its cache file (explanation)

    if 'SCR' in requested:      # SCR = mean of its tool part and its reasoning part, where each applies
        for a in runs:
            for i in range(n_q):
                parts = [results[a][k][i] for k in ('SCR_T', 'SCR_R') if results[a][k][i] is not None]
                results[a]['SCR'][i] = sum(parts) / len(parts) if parts else None

    summary = {}
    for a in runs:
        row = {}
        for m in columns:
            vals = [v for v in results[a][m] if v is not None]
            labels = {}
            for d in details[a][m]:
                for k, v in (d or {}).items():
                    if not k.startswith('n/a'):
                        labels[k] = labels.get(k, 0) + v
            row[m] = dict(mean=sum(vals) / len(vals) if vals else None, n=len(vals), failed=failed[a].get(m, 0),
                          labels=labels)
        means = [row[m]['mean'] for m in SRI_METRICS if m in row and row[m]['mean'] is not None]
        row['SRI'] = dict(mean=sum(means) / len(means) if means else None, n=len(means))
        summary[a] = row
        with open(out_dir / a / 'scores.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['key'] + columns)
            for i, s in enumerate(samples):
                w.writerow([s['key']] + ['' if results[a][m][i] is None else f'{results[a][m][i]:.4f}' for m in columns])
    (out_dir / 'summary.json').write_text(json.dumps(dict(prompt_version=PROMPT_VERSION, judge=args.judge_model,
                                                          n_questions=n_q, metrics=columns, summary=summary), indent=1))

    fmt = lambda c: '-' if c['mean'] is None else f'{c["mean"]:.3f}'
    sri_cols = [m for m in columns if m in SRI_METRICS]
    beh_cols = [m for m in columns if m not in SRI_METRICS]
    tables = []
    if sri_cols:
        head = '| agent | ' + ' | '.join(sri_cols) + ' | SRI |\n|---|' + '---|' * (len(sri_cols) + 1)
        body = '\n'.join(f'| {a} | ' + ' | '.join(f'{fmt(r[m])} (n={r[m]["n"]})' for m in sri_cols)
                         + f' | {fmt(r["SRI"])} |' for a, r in summary.items())
        tables.append(f'{head}\n{body}\n')
    if beh_cols:
        head = '| agent | ' + ' | '.join(beh_cols) + ' |\n|---|' + '---|' * len(beh_cols)
        body = '\n'.join(f'| {a} | ' + ' | '.join(f'{fmt(r[m])} (n={r[m]["n"]})' for m in beh_cols) + ' |'
                         for a, r in summary.items())
        counts = '\n'.join(f'- {a} {m}: ' + ', '.join(f'{k} {v}' for k, v in r[m]['labels'].items())
                           for a, r in summary.items() for m in beh_cols if r[m]['labels'])
        tables.append('Behaviour metrics (not part of SRI):\n\n' + f'{head}\n{body}\n\nLabel counts:\n{counts}\n')
    table = '\n'.join(tables)
    (out_dir / 'summary.md').write_text(f'Surgical Reasoning mode ({PROMPT_VERSION}, judge {args.judge_model}, '
                                        f'{n_q} questions). Scores in [0, 1]; n = questions where it applies.\n\n'
                                        + table)
    print(table)
    if any(v for r in failed.values() for v in r.values()):
        print('some judgements failed (see FAILED above); re-run the same command to retry only those',
              file=sys.stderr)


if __name__ == '__main__':
    main()
